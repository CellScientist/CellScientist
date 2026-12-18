from dataclasses import dataclass
import json
import logging
from typing import Any, Callable, Sequence

import backoff
import jsonschema
from dataclasses_json import DataClassJsonMixin
from ai_scientist.schema_validation import SchemaErrors, schema_errors

PromptType = str | dict | list
FunctionCallType = dict
OutputType = str | FunctionCallType


class LLMInfrastructureError(RuntimeError):
    """Base class for provider failures that must not consume a search node."""


class LLMProtocolError(LLMInfrastructureError):
    """The provider returned a response that violates the requested tool schema."""


class LLMTransportError(LLMInfrastructureError):
    """A provider request exhausted its bounded transport retries."""

logger = logging.getLogger("ai-scientist")


def parse_json_response(content: Any) -> dict:
    """Decode a complete JSON result, optionally wrapped in one Markdown fence.

    Do not search prose for a plausible nested object: examples, multiple
    decisions, truncated replies and refusals are not structured results.
    Scientific meaning is still determined by the model, then schema-validated.
    """
    if not isinstance(content, str):
        raise ValueError("provider did not return JSON text")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[0].lower() not in ("```json", "```") or lines[-1] != "```":
            raise ValueError("provider returned an incomplete JSON fence")
        text = "\n".join(lines[1:-1]).strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("provider JSON result must be an object")
    return value


def backoff_create(
    create_fn: Callable,
    retry_exceptions: Sequence[type[BaseException]],
    *args,
    **kwargs,
):
    """Call a provider with bounded retries for declared transport errors only."""
    retry_types = tuple(retry_exceptions)

    def log_retry(details):
        exc = details.get("exception")
        logger.warning(
            "Retryable provider error (attempt %s): %s: %s",
            details.get("tries"),
            type(exc).__name__,
            str(exc)[:200],
        )

    @backoff.on_exception(
        wait_gen=backoff.expo,
        exception=retry_types,
        max_tries=4,
        max_value=30,
        factor=1.5,
        on_backoff=log_retry,
    )
    def call_provider():
        return create_fn(*args, **kwargs)

    try:
        return call_provider()
    except retry_types as exc:
        raise LLMTransportError(
            f"provider transport failed after bounded retries: "
            f"{type(exc).__name__}: {str(exc)[:500]}"
        ) from None


def opt_messages_to_list(
    system_message: str | None, user_message: str | None
) -> list[dict[str, str]]:
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    if user_message:
        messages.append({"role": "user", "content": user_message})

    # OpenAI API requires at least one user message
    if messages and not any(m["role"] == "user" for m in messages):
        logger.warning("Only system message provided, adding empty user message to satisfy API requirements")
        messages.append({"role": "user", "content": "Please proceed with the above instructions."})

    return messages


def normalize_json_schema_value(value: Any, schema: dict[str, Any]) -> Any:
    """Apply lossless, schema-directed normalization before strict validation.

    Providers sometimes double-encode an object/array as JSON text or serialize
    a one-item array as its single value.  Those transformations are reversible
    without inventing content.  Other type mismatches are deliberately left for
    JSON Schema validation and a corrective model retry.
    """
    if not isinstance(schema, dict):
        return value

    expected_type = schema.get("type")
    expected_types = (
        set(expected_type)
        if isinstance(expected_type, list)
        else {expected_type} if isinstance(expected_type, str) else set()
    )
    if isinstance(value, str) and expected_types.intersection({"array", "object"}):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            decoded = value
        if decoded is not value:
            value = decoded

    # For a union such as ``["string", "array"]`` keep a valid string as a
    # string.  The old coercion wrapped every non-list value, which silently
    # changed ordinary prose fields into one-item arrays after adding the
    # explicit FinalizeIdea schema.
    if (
        "array" in expected_types
        and "string" not in expected_types
        and not isinstance(value, list)
    ):
        if value is None:
            return value
        value = [value]

    if isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            return [
                normalize_json_schema_value(item, item_schema)
                for item in value
            ]
        return value

    if isinstance(value, dict):
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return value
        coerced = dict(value)
        for key, property_schema in properties.items():
            if key in coerced and isinstance(property_schema, dict):
                coerced[key] = normalize_json_schema_value(
                    coerced[key], property_schema
                )
        return coerced

    return value


def compile_prompt_to_md(prompt: PromptType, _header_depth: int = 1) -> str:
    """Convert a prompt into markdown format"""
    try:
        logger.debug(f"compile_prompt_to_md input: type={type(prompt)}")
        if isinstance(prompt, (list, dict)):
            logger.debug(f"prompt content: {prompt}")

        if prompt is None:
            return ""

        if isinstance(prompt, str):
            return prompt.strip() + "\n"

        if isinstance(prompt, list):
            # Handle empty list case
            if not prompt:
                return ""
            # Special handling for multi-modal messages
            if all(isinstance(item, dict) and "type" in item for item in prompt):
                # For multi-modal messages, just pass through without modification
                return prompt

            try:
                result = "\n".join([f"- {s.strip()}" for s in prompt] + ["\n"])
                return result
            except Exception as e:
                logger.error(f"Error processing list items: {e}")
                logger.error("List contents:")
                for i, item in enumerate(prompt):
                    logger.error(f"  Item {i}: type={type(item)}, value={item}")
                raise

        if isinstance(prompt, dict):
            # Check if this is a single multi-modal message
            if "type" in prompt:
                return prompt

            # Regular dict processing
            try:
                out = []
                header_prefix = "#" * _header_depth
                for k, v in prompt.items():
                    logger.debug(f"Processing dict key: {k}")
                    out.append(f"{header_prefix} {k}\n")
                    out.append(compile_prompt_to_md(v, _header_depth=_header_depth + 1))
                return "\n".join(out)
            except Exception as e:
                logger.error(f"Error processing dict: {e}")
                logger.error(f"Dict contents: {prompt}")
                raise

        raise ValueError(f"Unsupported prompt type: {type(prompt)}")

    except Exception as e:
        logger.error("Error in compile_prompt_to_md:")
        logger.error(f"Input type: {type(prompt)}")
        logger.error(f"Input content: {prompt}")
        logger.error(f"Error: {str(e)}")
        raise


@dataclass
class FunctionSpec(DataClassJsonMixin):
    name: str
    json_schema: dict  # JSON schema
    description: str

    def __post_init__(self):
        # validate the schema
        jsonschema.Draft7Validator.check_schema(self.json_schema)

    def parse_and_validate(self, raw_value: Any, *, extra_errors=None) -> Any:
        """Parse one provider result through the shared tool-contract boundary."""
        value = raw_value
        if isinstance(value, str):
            value = json.loads(value)
        # Reflection is advisory metadata, but it is also a structured part of
        # the run archive.  Providers occasionally omit one top-level field
        # while returning the remaining review dimensions.  Normalize those
        # omissions to explicit ``not_assessable``/empty values at this single
        # protocol boundary; do not invent a scientific conclusion.
        if self.name == "reflect_on_experiment" and isinstance(value, dict):
            from ai_scientist.scientific_reflection import normalize_reflection

            value = normalize_reflection(dict(value), source="provider")
            value.setdefault("validity", "suspicious")
            value.setdefault("confidence", 0.0)
        value = normalize_json_schema_value(value, self.json_schema)
        errors = schema_errors(self.json_schema, value)
        # Tool callbacks must guard their own dependencies.  They may still
        # report independent facts (for example, a real column binding) while
        # the schema reports an unrelated missing field; semantic callbacks
        # such as scientific_contract_errors explicitly return no conclusion
        # until their structured fields are complete.
        if extra_errors is not None:
            errors.extend(extra_errors(value))
        if errors:
            raise SchemaErrors(errors)
        return value

    def correction_message(self, error: Exception) -> str:
        """Return concise validation feedback for the next protocol attempt."""
        if isinstance(error, SchemaErrors):
            detail = error.message
        elif isinstance(error, jsonschema.ValidationError):
            path = ".".join(str(part) for part in error.absolute_path) or "<root>"
            detail = (
                f"field {path}: {error.message}; received type "
                f"{type(error.instance).__name__}"
            )
        else:
            detail = f"{type(error).__name__}: {error}"
        message = (
            f"Your previous `{self.name}` tool call violated its JSON Schema: "
            f"{detail}. Call `{self.name}` again with arguments matching the "
            "provided schema exactly. Keep objects and arrays as JSON structures; "
            "do not encode them as prose, XML, or JSON strings."
        )
        if self.name == "FinalizeIdea":
            message += (
                " For FinalizeIdea, the arguments must be exactly an object with "
                "one top-level `idea` key, for example "
                "{\"idea\": {\"Name\": \"...\", \"Research Contract\": {...}}}; "
                "do not send an empty object or put `Name` and the other proposal "
                "fields at the top level."
            )
        return message

    @property
    def as_openai_tool_dict(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.json_schema,
            },
        }

    @property
    def openai_tool_choice_dict(self):
        return {
            "type": "function",
            "function": {"name": self.name},
        }
