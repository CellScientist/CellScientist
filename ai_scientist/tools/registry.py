"""Tool protocol shared by LLM callers and executable tool adapters.

The registry is deliberately small: tools expose metadata and a ``use_tool``
method, while this module owns schema generation, validation, dispatch, and a
stable result envelope.  This keeps the LLM-facing protocol independent from
individual tools and makes failures safe to feed back into the next turn.
"""

from __future__ import annotations

import copy
import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from jsonschema import Draft7Validator

from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.treesearch.backend.utils import LLMTransportError, backoff_create, parse_json_response


_TYPE_ALIASES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}


# Gemini's OpenAI-compatible gateway accepts a narrower JSON-Schema subset than
# the Draft 7 validator used by the project.  Keep this conversion at the
# provider boundary so the canonical schema and local validation remain
# unchanged for every other provider.
_GEMINI_UNSUPPORTED_SCHEMA_KEYS = {
    "$schema", "$id", "$ref", "$defs", "definitions",
    "additionalProperties", "pattern", "minLength", "maxLength",
    "minItems", "maxItems", "uniqueItems", "oneOf", "anyOf", "allOf",
    "not", "if", "then", "else", "contains", "patternProperties",
}


def gemini_compatible_schema(schema: Any) -> Any:
    """Copy a schema into Gemini's tool-declaration dialect.

    Choose an existing allowed representation for type unions: structured
    arrays/objects when their child schema is declared, otherwise prose strings.
    Original schemas continue to validate returned arguments locally. Traverse
    schema positions only: property names and enum/default values are data, not
    JSON Schema keywords, and must not be changed by the adapter.
    """
    if not isinstance(schema, dict):
        return copy.deepcopy(schema)
    converted = copy.deepcopy(schema)
    for key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
        converted.pop(key, None)
    if "const" in converted:
        converted["enum"] = [converted.pop("const")]
    if isinstance(converted.get("enum"), list):
        # Gemini rejects an enum containing the empty string even though it is
        # valid Draft 7. Optional fields use that value in the canonical
        # schema; removing the provider-only hint leaves local validation as
        # the source of truth for the allowed choices.
        enum_values = [
            value
            for value in converted["enum"]
            if not (isinstance(value, str) and not value.strip())
        ]
        if enum_values:
            converted["enum"] = enum_values
        else:
            converted.pop("enum", None)
    declared = converted.get("type")
    if isinstance(declared, list):
        if "array" in declared and "items" in converted:
            selected = "array"
        elif "object" in declared and "properties" in converted:
            selected = "object"
        elif "string" in declared:
            selected = "string"
        else:
            selected = next((t for t in declared if t != "null"), "null")
        converted["type"] = selected
    for key in ("properties",):
        if isinstance(converted.get(key), dict):
            converted[key] = {
                name: gemini_compatible_schema(child)
                for name, child in converted[key].items()
            }
    for key in ("items",):
        if key in converted:
            child = converted[key]
            converted[key] = (
                [gemini_compatible_schema(item) for item in child]
                if isinstance(child, list) else gemini_compatible_schema(child)
            )
    return converted


def gemini_compatible_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Copy one OpenAI tool declaration with Gemini-compatible parameters."""
    converted = dict(tool)
    function = dict(converted.get("function", {}))
    if "parameters" in function:
        function["parameters"] = gemini_compatible_schema(function["parameters"])
    converted["function"] = function
    return converted

# Native single-cell transformations communicate through these logical files.
# The names are part of the runtime protocol, not a model preference. Keeping
# one table here lets contract-plan normalization and tool dispatch agree on the
# same artifact identity.
NATIVE_ARTIFACT_OUTPUT_NAMES = {
    "ScanpyQC": "scanpy_qc.h5ad",
    "ScanpyPreprocess": "scanpy_preprocessed.h5ad",
    "ScanpyDifferentialExpression": "scanpy_differential_expression.json",
    "ScVIIntegration": "scvi_integrated.h5ad",
}


@dataclass(frozen=True)
class ToolExecutionResult:
    """Stable result envelope returned by every registry dispatch."""

    tool_name: str
    ok: bool
    output: Any = None
    error: Optional[str] = None
    execution_id: Optional[str] = None
    duration_s: Optional[float] = None
    argument_source: str = "model"
    model_arguments: Any = None
    effective_arguments: Any = None

    def to_prompt(self) -> str:
        """Render a bounded, readable result for the next LLM turn."""
        envelope = {
            "execution_receipt": {
                "execution_id": self.execution_id,
                "tool_name": self.tool_name,
                "ok": self.ok,
                "duration_s": self.duration_s,
            },
            "output": self.output if self.ok else None,
            "error": None if self.ok else (self.error or "unknown error"),
        }
        return json.dumps(envelope, ensure_ascii=False, default=str)


@dataclass
class ToolLoopResult:
    """Result of a provider-native, possibly multi-step tool conversation."""

    output: Any
    messages: List[Dict[str, Any]]
    tool_results: List[ToolExecutionResult]
    rounds: int
    terminal_tool: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


class ToolRegistry:
    """Register executable tools and expose an LLM-compatible tool schema."""

    def __init__(self, tools: Iterable[BaseTool] = ()):
        self._tools: Dict[str, BaseTool] = {}
        for tool in tools:
            self.register(tool)

    @staticmethod
    def _openai_request_with_retry(create: Any, kwargs: Mapping[str, Any]) -> Any:
        """Execute one provider request with the shared bounded retry policy.

        Native tool loops used to call the OpenAI-compatible client directly,
        unlike ordinary model queries.  A transient gateway timeout therefore
        escaped a worker as an SDK exception and terminated the whole search.
        Converting it to ``LLMTransportError`` gives it the same retry and
        non-scientific-failure handling as every other model request.
        """
        import openai

        retryable = (
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        )
        return backoff_create(create, retryable, **dict(kwargs))

    @property
    def names(self) -> List[str]:
        return list(self._tools)

    @property
    def tools(self) -> List[BaseTool]:
        """Return registered tools in stable registration order."""
        return list(self._tools.values())

    def register(self, tool: BaseTool) -> None:
        if not isinstance(tool, BaseTool):
            raise TypeError("ToolRegistry only accepts BaseTool instances")
        if not tool.name or not isinstance(tool.name, str):
            raise ValueError("Tool name must be a non-empty string")
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        # Validate eagerly so a malformed tool cannot reach the LLM.
        Draft7Validator.check_schema(self.schema_for(tool))
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name}") from exc

    @staticmethod
    def schema_for(tool: BaseTool) -> Dict[str, Any]:
        """Convert the existing parameter metadata to Draft 7 JSON Schema."""
        # Complex native tools may provide an explicit nested schema.  The
        # original BaseTool metadata is intentionally flat for legacy tools,
        # so treating a ``dict`` parameter as an opaque object loses all
        # required inner fields at the provider boundary.
        explicit_schema = getattr(tool, "json_schema", None)
        if explicit_schema is not None:
            if not isinstance(explicit_schema, dict):
                raise ValueError(f"Tool {tool.name} json_schema must be an object")
            Draft7Validator.check_schema(explicit_schema)
            return explicit_schema
        properties: Dict[str, Any] = {}
        required: List[str] = []
        for parameter in tool.parameters:
            name = parameter.get("name")
            if not name or not isinstance(name, str):
                raise ValueError(f"Tool {tool.name} has a parameter without a name")
            raw_type = str(parameter.get("type", "string")).lower()
            if raw_type not in _TYPE_ALIASES:
                raise ValueError(
                    f"Unsupported parameter type {raw_type!r} in tool {tool.name}"
                )
            property_schema: Dict[str, Any] = {
                "type": _TYPE_ALIASES[raw_type],
                "description": parameter.get("description", ""),
            }
            if "default" in parameter:
                property_schema["default"] = parameter["default"]
            else:
                required.append(name)
            properties[name] = property_schema

        schema: Dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }
        if required:
            schema["required"] = required
        return schema

    def openai_tools(self, *, model: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return tools in the OpenAI-compatible ``tools`` request format."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": self.schema_for(tool),
                },
            }
            for tool in self._tools.values()
        ]
        if model and model.casefold().startswith("gemini"):
            return [gemini_compatible_tool(tool) for tool in tools]
        return tools

    def anthropic_tools(self) -> List[Dict[str, Any]]:
        """Return tools in the Anthropic Messages API format."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": self.schema_for(tool),
            }
            for tool in self._tools.values()
        ]

    def function_specs(self) -> List[Any]:
        """Return the repository's FunctionSpec objects without an import cycle."""
        from ai_scientist.treesearch.backend import FunctionSpec

        return [
            FunctionSpec(
                name=tool.name,
                description=tool.description,
                json_schema=self.schema_for(tool),
            )
            for tool in self._tools.values()
        ]

    def describe_for_prompt(self) -> str:
        return "\n\n".join(
            f'- **{tool.name}**: {tool.description}\n'
            f"  Parameters: {json.dumps(self.schema_for(tool), ensure_ascii=False)}"
            for tool in self._tools.values()
        )

    @staticmethod
    def _normalize_native_artifact_arguments(
        name: str, arguments: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Pin required single-cell outputs to the active run's artifact dir.

        The model is told where native outputs belong, but the registry is the
        execution boundary and must enforce that contract even when a model
        emits a convenient ``working/...`` path.  This is enabled only for a
        run that explicitly provides ``AI_SCIENTIST_NATIVE_TOOL_ARTIFACT_DIR``;
        standalone tool use and ideation retain their caller-selected paths.
        """
        artifact_dir = os.environ.get("AI_SCIENTIST_NATIVE_TOOL_ARTIFACT_DIR")
        output_names = NATIVE_ARTIFACT_OUTPUT_NAMES
        if not artifact_dir or name not in output_names or "output_path" not in arguments:
            return dict(arguments), None

        target_dir = Path(artifact_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        normalized = dict(arguments)
        requested = dict(arguments)
        normalized["output_path"] = str(target_dir / output_names[name])
        if requested["output_path"] == normalized["output_path"]:
            return normalized, None
        return normalized, requested

    def protocol_healthcheck(self, *, record: bool = True) -> Dict[str, Any]:
        """Fail closed when registered tools cannot be executed through the registry."""
        checks: List[Dict[str, Any]] = []
        errors: List[str] = []
        if not self._tools:
            errors.append("registry has no tools")
        for name, tool in self._tools.items():
            item: Dict[str, Any] = {
                "name": name,
                "adapter": f"{tool.__class__.__module__}.{tool.__class__.__qualname__}",
                "execution_mode": getattr(tool, "execution_mode", "python_adapter"),
                "telemetry_kind": getattr(tool, "telemetry_kind", "tool"),
            }
            try:
                schema = self.schema_for(tool)
                Draft7Validator.check_schema(schema)
                if not callable(getattr(tool, "use_tool", None)):
                    raise TypeError("adapter has no callable use_tool")
                if item["execution_mode"] in ("prompt", "prompt_simulation", "generated_code"):
                    raise ValueError("prompt-simulated tools are prohibited")
                item["schema"] = schema
                item["ok"] = True
            except Exception as exc:
                item["ok"] = False
                item["error"] = f"{type(exc).__name__}: {exc}"
                errors.append(f"{name}: {item['error']}")
            checks.append(item)
        report = {
            "ok": not errors,
            "tool_count": len(self._tools),
            "tools": checks,
            "errors": errors,
            "execution_policy": "registry_only_no_generated_code",
        }
        if record:
            try:
                from ai_scientist.observability import get_active_archive

                archive = get_active_archive()
                if archive is not None:
                    archive.record("tool_protocol_healthcheck", report)
            except Exception:
                pass
        if errors:
            raise RuntimeError("tool protocol healthcheck failed: " + "; ".join(errors))
        return report

    def execute(
        self,
        name: str,
        arguments: Mapping[str, Any] | str,
        *,
        arguments_override: Mapping[str, Any] | None = None,
        argument_source: str = "model",
    ) -> ToolExecutionResult:
        """Validate and execute a tool call from text or a parsed JSON object."""
        started = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        execution_id = uuid.uuid4().hex
        tool: Optional[BaseTool] = None
        model_arguments: Any = arguments
        effective_arguments: Any = (
            dict(arguments_override) if arguments_override is not None else arguments
        )
        requested_arguments: dict[str, Any] | None = None
        try:
            tool = self.get(name)
            # Use the same schema boundary as forced result/reflection calls.
            # The lazy import avoids coupling registry construction to backend
            # provider initialization.
            from ai_scientist.treesearch.backend.utils import FunctionSpec

            spec = FunctionSpec(
                name=tool.name,
                description=tool.description,
                json_schema=self.schema_for(tool),
            )
            try:
                effective_arguments = spec.parse_and_validate(
                    effective_arguments,
                    extra_errors=getattr(tool, "argument_errors", None),
                )
            except Exception as exc:
                raise ValueError(
                    "invalid arguments: " + spec.correction_message(exc)
                ) from exc
            normalized_arguments, requested_arguments = (
                self._normalize_native_artifact_arguments(name, effective_arguments)
            )
            effective_arguments = normalized_arguments
            output = tool.use_tool(**normalized_arguments)
            duration_s = time.perf_counter() - started
            result = ToolExecutionResult(
                tool_name=name,
                ok=True,
                output=output,
                execution_id=execution_id,
                duration_s=duration_s,
                argument_source=argument_source,
                model_arguments=model_arguments,
                effective_arguments=effective_arguments,
            )
        except Exception as exc:
            result = ToolExecutionResult(
                tool_name=name,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                execution_id=execution_id,
                duration_s=time.perf_counter() - started,
                argument_source=argument_source,
                model_arguments=model_arguments,
                effective_arguments=effective_arguments,
            )
        try:
            from ai_scientist.observability import get_active_archive

            archive = get_active_archive()
            if archive is not None:
                archive.record(
                    "tool_call",
                    {
                        "tool_name": name,
                        "execution_id": execution_id,
                        "started_at": started_at,
                        "ended_at": datetime.now(timezone.utc).isoformat(),
                        "adapter": (
                            f"{tool.__class__.__module__}.{tool.__class__.__qualname__}"
                            if tool is not None
                            else None
                        ),
                        "execution_mode": getattr(tool, "execution_mode", "python_adapter"),
                        "generated_code": False,
                        "telemetry_kind": getattr(tool, "telemetry_kind", "tool"),
                        "arguments": result.effective_arguments,
                        "model_arguments": result.model_arguments,
                        "argument_source": result.argument_source,
                        "requested_arguments": requested_arguments,
                        "ok": result.ok,
                        "output": result.output,
                        "error": result.error,
                        "duration_s": result.duration_s,
                    },
                )
        except Exception:
            # Archiving must never make a scientific run fail.
            pass
        return result

    @staticmethod
    def _field(value: Any, name: str, default: Any = None) -> Any:
        """Read both SDK objects and dicts, which keeps the loop easy to test."""
        if isinstance(value, Mapping):
            return value.get(name, default)
        return getattr(value, name, default)

    @classmethod
    def _openai_tool_call(cls, call: Any) -> Dict[str, Any]:
        function = cls._field(call, "function", {})
        return {
            "id": cls._field(call, "id", "tool_call"),
            "type": cls._field(call, "type", "function"),
            "function": {
                "name": cls._field(function, "name", ""),
                "arguments": cls._field(function, "arguments", "{}"),
            },
        }

    @classmethod
    def _openai_assistant_message(cls, message: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "role": "assistant",
            "content": cls._field(message, "content"),
        }
        calls = cls._field(message, "tool_calls") or []
        if calls:
            result["tool_calls"] = [cls._openai_tool_call(call) for call in calls]
        # A few OpenAI-compatible servers still emit the deprecated shape.
        legacy_call = cls._field(message, "function_call")
        if calls == [] and legacy_call:
            result["function_call"] = {
                "name": cls._field(legacy_call, "name", ""),
                "arguments": cls._field(legacy_call, "arguments", "{}"),
            }
        return result

    def run_openai_loop(
        self,
        client: Any,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_rounds: int = 8,
        terminal_tools: Iterable[str] = (),
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tool_choice: Any = "auto",
        first_tool_name: Optional[str] = None,
        required_tool_names: Iterable[str] = (),
        required_tool_arguments: Optional[Mapping[str, Mapping[str, Any]]] = None,
        final_tool_name: Optional[str] = None,
        final_tool_start_round: Optional[int] = None,
        on_tool_result: Optional[Callable[[ToolExecutionResult], None]] = None,
        **request_kwargs: Any,
    ) -> ToolLoopResult:
        """Run an OpenAI-compatible tool-call loop until text or a terminal tool.

        The assistant tool-call message and every tool result are retained in
        ``messages`` so callers can continue the same conversation.  Validation
        and failures always go through :meth:`execute` and are fed back to the
        model as ordinary tool messages.
        """
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if first_tool_name is not None and first_tool_name not in self._tools:
            raise ValueError(f"first_tool_name is not registered: {first_tool_name}")
        if final_tool_name is not None and final_tool_name not in self._tools:
            raise ValueError(f"final_tool_name is not registered: {final_tool_name}")
        if final_tool_start_round is not None and not (
            1 <= final_tool_start_round <= max_rounds
        ):
            raise ValueError("final_tool_start_round must be within the tool-loop budget")
        required_order = list(dict.fromkeys(required_tool_names))
        planned_arguments = {
            str(name): dict(arguments)
            for name, arguments in (required_tool_arguments or {}).items()
        }
        unknown_required = [name for name in required_order if name not in self._tools]
        if unknown_required:
            raise ValueError(
                "required tools are not registered: " + ", ".join(unknown_required)
            )
        history = [dict(message) for message in messages]
        terminal: Set[str] = set(terminal_tools)
        results: List[ToolExecutionResult] = []
        last_content: Any = None

        for round_index in range(1, max_rounds + 1):
            completed_tools = {result.tool_name for result in results if result.ok}
            pending_required = [
                name for name in required_order if name not in completed_tools
            ]
            forced_tool = (
                first_tool_name
                if round_index == 1 and first_tool_name
                else pending_required[0]
                if pending_required
                else final_tool_name
                if final_tool_name
                and final_tool_start_round is not None
                and round_index >= final_tool_start_round
                else None
            )
            kwargs = dict(request_kwargs)
            kwargs.update(
                {
                    "model": model,
                    "messages": history,
                    "tools": self.openai_tools(model=model),
                    "tool_choice": (
                        {
                            "type": "function",
                            "function": {"name": forced_tool},
                        }
                        if forced_tool
                        else tool_choice
                    ),
                }
            )
            if model.casefold().startswith("gemini") and forced_tool:
                # This gateway may ignore a named choice and return prose.
                # A singleton declaration plus required enforces the same tool.
                kwargs["tools"] = [
                    tool for tool in kwargs["tools"]
                    if tool["function"]["name"] == forced_tool
                ]
                kwargs["tool_choice"] = "required"
            if temperature is not None:
                kwargs["temperature"] = temperature
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

            request_started = time.perf_counter()
            try:
                try:
                    response = self._openai_request_with_retry(
                        client.chat.completions.create, kwargs
                    )
                except Exception as exc:
                    import openai

                    if not (
                        isinstance(exc, openai.BadRequestError)
                        and forced_tool
                        and isinstance(kwargs.get("tool_choice"), Mapping)
                    ):
                        raise
                    # Compatibility for gateways that support tool calls but
                    # reject OpenAI's named tool_choice object. Restrict the
                    # exposed schema to the required tool, then use the
                    # standard `required` mode without weakening call order.
                    kwargs["tools"] = [
                        tool
                        for tool in kwargs["tools"]
                        if tool.get("function", {}).get("name") == forced_tool
                    ]
                    kwargs["tool_choice"] = "required"
                    response = self._openai_request_with_retry(
                        client.chat.completions.create, kwargs
                    )
            except Exception as exc:
                self._record_llm_event(
                    model=model,
                    provider="openai_compatible",
                    request=kwargs,
                    response=None,
                    duration_s=time.perf_counter() - request_started,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._record_llm_event(
                model=model,
                provider="openai_compatible",
                request=kwargs,
                response=response,
                usage=self._field(response, "usage"),
                duration_s=time.perf_counter() - request_started,
            )
            choices = self._field(response, "choices", [])
            if not choices:
                return ToolLoopResult(
                    output=None,
                    messages=history,
                    tool_results=results,
                    rounds=round_index,
                    error="LLM response did not contain a choice",
                )
            message = self._field(choices[0], "message", {})
            assistant_message = self._openai_assistant_message(message)
            history.append(assistant_message)
            last_content = assistant_message.get("content")
            calls = assistant_message.get("tool_calls", [])
            if not calls and assistant_message.get("function_call"):
                legacy = assistant_message["function_call"]
                calls = [{
                    "id": "legacy_function_call",
                    "type": "function",
                    "function": legacy,
                }]

            if not calls:
                # Only explicitly opted-in, data-only terminal adapters may
                # accept JSON content. Research/execution tools must still be
                # called natively, and every accepted result uses execute()'s
                # canonical schema and validation callback.
                protocol_error = None
                if (forced_tool in terminal and model.casefold().startswith("gemini")
                        and getattr(self.get(forced_tool), "accepts_json_content", False)
                        and self._field(choices[0], "finish_reason") == "stop"
                        and not self._field(message, "refusal")):
                    try:
                        arguments = parse_json_response(last_content)
                    except (TypeError, ValueError) as exc:
                        protocol_error = str(exc)
                    else:
                        execution = self.execute(forced_tool, arguments, argument_source="assistant_json")
                        results.append(execution)
                        if on_tool_result is not None:
                            on_tool_result(execution)
                        if execution.ok:
                            return ToolLoopResult(
                                output=execution.output, messages=history, tool_results=results,
                                rounds=round_index, terminal_tool=forced_tool,
                            )
                        protocol_error = execution.error
                if forced_tool or tool_choice == "required" or isinstance(tool_choice, Mapping):
                    detail = protocol_error or (
                        "provider returned no required tool call "
                        f"(finish_reason={self._field(choices[0], 'finish_reason', 'unknown')})"
                    )
                    if round_index < max_rounds:
                        history.append({"role": "user", "content": (
                            f"Structured response error: {detail}. "
                            f"Call {forced_tool or 'the required tool'} with all required arguments. "
                            "Do not answer in prose."
                        )})
                        continue
                    return ToolLoopResult(
                        output=last_content or "", messages=history, tool_results=results,
                        rounds=round_index, error=f"tool protocol failed after {round_index} rounds: {detail}",
                    )
                return ToolLoopResult(
                    output=last_content or "",
                    messages=history,
                    tool_results=results,
                    rounds=round_index,
                )

            terminal_result: Optional[ToolExecutionResult] = None
            for call in calls:
                function = call.get("function", {})
                name = function.get("name", "")
                use_plan = forced_tool == name and name in planned_arguments
                execution = self.execute(
                    name,
                    function.get("arguments", "{}"),
                    arguments_override=(planned_arguments[name] if use_plan else None),
                    argument_source=("research_contract" if use_plan else "model"),
                )
                results.append(execution)
                if on_tool_result is not None:
                    on_tool_result(execution)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", "tool_call"),
                        "name": name,
                        "content": execution.to_prompt(),
                    }
                )
                if name in terminal and execution.ok:
                    terminal_result = execution

            if terminal_result is not None:
                return ToolLoopResult(
                    output=terminal_result.output,
                    messages=history,
                    tool_results=results,
                    rounds=round_index,
                    terminal_tool=terminal_result.tool_name,
                )

        return ToolLoopResult(
            output=last_content or "",
            messages=history,
            tool_results=results,
            rounds=max_rounds,
            error=f"tool loop exceeded max_rounds={max_rounds}",
        )

    @classmethod
    def _anthropic_block(cls, block: Any) -> Dict[str, Any]:
        if isinstance(block, Mapping):
            return dict(block)
        result: Dict[str, Any] = {}
        for key in ("type", "text", "id", "name", "input", "content", "is_error"):
            value = getattr(block, key, None)
            if value is not None:
                result[key] = value
        return result

    @staticmethod
    def _record_llm_event(
        *,
        model: str,
        provider: str,
        request: Any,
        response: Any,
        usage: Any = None,
        duration_s: float,
        status: str = "success",
        error: Any = None,
    ) -> None:
        try:
            from ai_scientist.observability import record_llm_call

            record_llm_call(
                model=model,
                provider=provider,
                request=request,
                response=response,
                usage=usage,
                duration_s=duration_s,
                status=status,
                error=error,
            )
        except Exception:
            pass

    def run_anthropic_loop(
        self,
        client: Any,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_message: Optional[str] = None,
        max_rounds: int = 8,
        terminal_tools: Iterable[str] = (),
        temperature: Optional[float] = None,
        max_tokens: int = 20000,
        first_tool_name: Optional[str] = None,
        required_tool_names: Iterable[str] = (),
        required_tool_arguments: Optional[Mapping[str, Mapping[str, Any]]] = None,
        final_tool_name: Optional[str] = None,
        final_tool_start_round: Optional[int] = None,
        on_tool_result: Optional[Callable[[ToolExecutionResult], None]] = None,
        **request_kwargs: Any,
    ) -> ToolLoopResult:
        """Run the equivalent loop for Anthropic's native Messages protocol."""
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if first_tool_name is not None and first_tool_name not in self._tools:
            raise ValueError(f"first_tool_name is not registered: {first_tool_name}")
        if final_tool_name is not None and final_tool_name not in self._tools:
            raise ValueError(f"final_tool_name is not registered: {final_tool_name}")
        if final_tool_start_round is not None and not (
            1 <= final_tool_start_round <= max_rounds
        ):
            raise ValueError("final_tool_start_round must be within the tool-loop budget")
        required_order = list(dict.fromkeys(required_tool_names))
        planned_arguments = {
            str(name): dict(arguments)
            for name, arguments in (required_tool_arguments or {}).items()
        }
        unknown_required = [name for name in required_order if name not in self._tools]
        if unknown_required:
            raise ValueError(
                "required tools are not registered: " + ", ".join(unknown_required)
            )
        history = [dict(message) for message in messages]
        terminal: Set[str] = set(terminal_tools)
        results: List[ToolExecutionResult] = []
        last_text = ""

        for round_index in range(1, max_rounds + 1):
            completed_tools = {result.tool_name for result in results if result.ok}
            pending_required = [
                name for name in required_order if name not in completed_tools
            ]
            forced_tool = (
                first_tool_name
                if round_index == 1 and first_tool_name
                else pending_required[0]
                if pending_required
                else final_tool_name
                if final_tool_name
                and final_tool_start_round is not None
                and round_index >= final_tool_start_round
                else None
            )
            kwargs = dict(request_kwargs)
            kwargs.update(
                {
                    "model": model,
                    "messages": history,
                    "max_tokens": max_tokens,
                    "tools": self.anthropic_tools(),
                }
            )
            if system_message is not None:
                kwargs["system"] = system_message
            if temperature is not None:
                kwargs["temperature"] = temperature
            if forced_tool:
                kwargs["tool_choice"] = {
                    "type": "tool",
                    "name": forced_tool,
                }
            request_started = time.perf_counter()
            try:
                # Anthropic clients are not used for the configured Claude
                # gateway today, but retain the same normalized failure type
                # when their SDK exposes a transient transport exception.
                try:
                    response = client.messages.create(**kwargs)
                except Exception as exc:
                    name = type(exc).__name__
                    if any(token in name for token in ("Timeout", "Connection", "RateLimit", "InternalServer")):
                        raise LLMTransportError(
                            f"provider transport failed: {name}: {str(exc)[:500]}"
                        ) from None
                    raise
            except Exception as exc:
                self._record_llm_event(
                    model=model,
                    provider="anthropic",
                    request=kwargs,
                    response=None,
                    duration_s=time.perf_counter() - request_started,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._record_llm_event(
                model=model,
                provider="anthropic",
                request=kwargs,
                response=response,
                usage=self._field(response, "usage"),
                duration_s=time.perf_counter() - request_started,
            )
            blocks = [self._anthropic_block(block) for block in (self._field(response, "content", []) or [])]
            history.append({"role": "assistant", "content": blocks})
            tool_uses = [block for block in blocks if block.get("type") == "tool_use"]
            text_blocks = [block.get("text", "") for block in blocks if block.get("type") == "text"]
            last_text = "\n".join(text for text in text_blocks if text)
            if not tool_uses:
                return ToolLoopResult(
                    output=last_text,
                    messages=history,
                    tool_results=results,
                    rounds=round_index,
                )

            result_blocks = []
            terminal_result: Optional[ToolExecutionResult] = None
            for use in tool_uses:
                name = use.get("name", "")
                use_plan = forced_tool == name and name in planned_arguments
                execution = self.execute(
                    name,
                    use.get("input", {}),
                    arguments_override=(planned_arguments[name] if use_plan else None),
                    argument_source=("research_contract" if use_plan else "model"),
                )
                results.append(execution)
                if on_tool_result is not None:
                    on_tool_result(execution)
                result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": use.get("id", "tool_use"),
                        "content": execution.to_prompt(),
                        "is_error": not execution.ok,
                    }
                )
                if name in terminal and execution.ok:
                    terminal_result = execution
            history.append({"role": "user", "content": result_blocks})

            if terminal_result is not None:
                return ToolLoopResult(
                    output=terminal_result.output,
                    messages=history,
                    tool_results=results,
                    rounds=round_index,
                    terminal_tool=terminal_result.tool_name,
                )

        return ToolLoopResult(
            output=last_text,
            messages=history,
            tool_results=results,
            rounds=max_rounds,
            error=f"tool loop exceeded max_rounds={max_rounds}",
        )
