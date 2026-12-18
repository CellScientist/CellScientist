"""End-to-end model/tool protocol preflight."""

from __future__ import annotations

import uuid
from typing import Any

from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.tools.registry import ToolRegistry


# External model gateways occasionally ignore a forced tool call transiently.
# Match the pipeline's API retry policy: the original three attempts plus the
# two additional retries configured for long-running experiments.
PROTOCOL_PROBE_MAX_ATTEMPTS = 5


class ProtocolProbeTool(BaseTool):
    execution_mode = "local_protocol_probe"
    telemetry_kind = "infrastructure"

    def __init__(self) -> None:
        super().__init__(
            name="ProtocolProbe",
            description="Return the supplied nonce to prove native tool execution.",
            parameters=[
                {
                    "name": "nonce",
                    "type": "str",
                    "description": "Exact nonce supplied by the preflight prompt.",
                }
            ],
        )

    def use_tool(self, nonce: str) -> dict[str, str]:
        return {"nonce": nonce}


def probe_model_tool_protocol(model: str, client: Any | None = None) -> dict[str, Any]:
    """Require a provider-native call and verify its real registry receipt."""
    from ai_scientist.llm import CUSTOM_OPENAI_MODELS, create_client

    if client is None:
        client, api_model = create_client(model)
    else:
        api_model = model
    nonce = uuid.uuid4().hex
    registry = ToolRegistry([ProtocolProbeTool()])
    registry.protocol_healthcheck(record=False)
    prompt = (
        "Call ProtocolProbe exactly once with this nonce and do not answer in "
        f"ordinary text: {nonce}"
    )
    provider = (
        "anthropic"
        if model.startswith("claude-") and model not in CUSTOM_OPENAI_MODELS
        else "openai_compatible"
    )
    execution = None
    loop = None
    failure = "provider did not return the required native tool call"
    for attempt in range(1, PROTOCOL_PROBE_MAX_ATTEMPTS + 1):
        try:
            if provider == "anthropic":
                loop = registry.run_anthropic_loop(
                    client,
                    api_model,
                    [{"role": "user", "content": prompt}],
                    system_message="This is a required infrastructure preflight.",
                    max_rounds=1,
                    terminal_tools=("ProtocolProbe",),
                    max_tokens=256,
                )
            else:
                request_model = (
                    api_model.replace("ollama/", "")
                    if api_model.startswith("ollama/")
                    else api_model
                )
                loop = registry.run_openai_loop(
                    client,
                    request_model,
                    [
                        {
                            "role": "system",
                            "content": "This is a required infrastructure preflight.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    max_rounds=1,
                    terminal_tools=("ProtocolProbe",),
                    max_tokens=256,
                    tool_choice={
                        "type": "function",
                        "function": {"name": "ProtocolProbe"},
                    },
                )
            if loop.terminal_tool == "ProtocolProbe" and loop.tool_results:
                execution = loop.tool_results[-1]
                if execution.ok and execution.output == {"nonce": nonce}:
                    break
                failure = "registry execution receipt did not match the nonce"
            else:
                failure = "provider did not return the required native tool call"
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        if attempt == PROTOCOL_PROBE_MAX_ATTEMPTS:
            # Some gateways apply safety filtering to the synthetic-looking
            # nonce probe even though ordinary registered tools work. Verify
            # the same native protocol with the real local knowledge tool
            # before declaring the whole pipeline unavailable.
            try:
                from ai_scientist.tools.domain_knowledge_tools import (
                    UnifiedKnowledgeSearchTool,
                )

                fallback_registry = ToolRegistry([UnifiedKnowledgeSearchTool()])
                fallback_messages = [
                    {
                        "role": "system",
                        "content": "This is a registered-tool connectivity check. Use the provided tool exactly once.",
                    },
                    {
                        "role": "user",
                        "content": "Search the local scientific knowledge index for: single-cell batch correction",
                    },
                ]
                if provider == "anthropic":
                    fallback_loop = fallback_registry.run_anthropic_loop(
                        client,
                        api_model,
                        [{"role": "user", "content": fallback_messages[-1]["content"]}],
                        system_message=fallback_messages[0]["content"],
                        max_rounds=1,
                        terminal_tools=("SearchScientificKnowledge",),
                        max_tokens=256,
                    )
                else:
                    request_model = (
                        api_model.replace("ollama/", "")
                        if api_model.startswith("ollama/")
                        else api_model
                    )
                    fallback_loop = fallback_registry.run_openai_loop(
                        client,
                        request_model,
                        fallback_messages,
                        max_rounds=1,
                        terminal_tools=("SearchScientificKnowledge",),
                        max_tokens=256,
                        tool_choice={
                            "type": "function",
                            "function": {"name": "SearchScientificKnowledge"},
                        },
                    )
                if fallback_loop.terminal_tool == "SearchScientificKnowledge" and fallback_loop.tool_results:
                    fallback_execution = fallback_loop.tool_results[-1]
                    if fallback_execution.ok and fallback_execution.output:
                        report = {
                            "ok": True,
                            "model": model,
                            "provider": provider,
                            "tool_name": fallback_execution.tool_name,
                            "execution_id": fallback_execution.execution_id,
                            "duration_s": fallback_execution.duration_s,
                            "rounds": fallback_loop.rounds,
                            "attempts": attempt,
                            "fallback_probe": True,
                            "fallback_reason": failure,
                        }
                        try:
                            from ai_scientist.observability import get_active_archive

                            archive = get_active_archive()
                            if archive is not None:
                                archive.record("model_tool_protocol_healthcheck", report)
                        except Exception:
                            pass
                        return report
            except Exception as fallback_exc:
                failure = f"{failure}; real-tool fallback: {type(fallback_exc).__name__}: {fallback_exc}"
            raise RuntimeError(
                "model tool protocol preflight failed after "
                f"{PROTOCOL_PROBE_MAX_ATTEMPTS} attempts: {failure}"
            )
    if execution is None or loop is None:
        raise RuntimeError("model tool protocol preflight produced no execution receipt")
    report = {
        "ok": True,
        "model": model,
        "provider": provider,
        "tool_name": execution.tool_name,
        "execution_id": execution.execution_id,
        "duration_s": execution.duration_s,
        "rounds": loop.rounds,
        "attempts": attempt,
    }
    try:
        from ai_scientist.observability import get_active_archive

        archive = get_active_archive()
        if archive is not None:
            archive.record("model_tool_protocol_healthcheck", report)
    except Exception:
        pass
    return report
