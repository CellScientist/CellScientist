import time
import os
import logging

from .utils import (
    FunctionSpec,
    LLMProtocolError,
    OutputType,
    opt_messages_to_list,
    backoff_create,
)
from funcy import notnone, once, select_values
import anthropic
import jsonschema
from ai_scientist.observability import record_llm_call


logger = logging.getLogger("ai-scientist")


ANTHROPIC_TIMEOUT_EXCEPTIONS = (
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.InternalServerError,
    anthropic.APIStatusError,
)

def get_ai_client(model : str, max_retries=2) -> anthropic.AnthropicBedrock:
    client = anthropic.AnthropicBedrock(max_retries=max_retries)
    return client

def query(
    system_message: str | None,
    user_message: str | None,
    func_spec: FunctionSpec | None = None,
    **model_kwargs,
) -> tuple[OutputType, float, int, int, dict]:
    client = get_ai_client(model_kwargs.get("model"), max_retries=0)

    filtered_kwargs: dict = select_values(notnone, model_kwargs)  # type: ignore
    if "max_tokens" not in filtered_kwargs:
        filtered_kwargs["max_tokens"] = 8192  # default for Claude models

    # Anthropic doesn't allow not having a user messages
    # if we only have system msg -> use it as user msg
    if system_message is not None and user_message is None:
        system_message, user_message = user_message, system_message

    # Anthropic passes the system messages as a separate argument
    if system_message is not None:
        filtered_kwargs["system"] = system_message

    messages = opt_messages_to_list(None, user_message)

    if func_spec is not None:
        filtered_kwargs["tools"] = [
            {
                "name": func_spec.name,
                "description": func_spec.description,
                "input_schema": func_spec.json_schema,
            }
        ]
        filtered_kwargs["tool_choice"] = {"type": "tool", "name": func_spec.name}

    req_time = 0.0
    in_tokens = 0
    out_tokens = 0
    message = None
    output: OutputType | None = None
    protocol_errors = []
    attempts = 3 if func_spec is not None else 1
    for protocol_attempt in range(1, attempts + 1):
        t0 = time.time()
        message = backoff_create(
            client.messages.create,
            ANTHROPIC_TIMEOUT_EXCEPTIONS,
            messages=messages,
            **filtered_kwargs,
        )
        duration = time.time() - t0
        req_time += duration
        usage = getattr(message, "usage", None)
        in_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        out_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        record_llm_call(
            model=str(filtered_kwargs.get("model", "unknown")),
            provider="anthropic",
            request={
                "messages": messages,
                "parameters": filtered_kwargs,
                "protocol_attempt": protocol_attempt,
            },
            response=message,
            usage=usage,
            duration_s=duration,
        )
        blocks = list(getattr(message, "content", []) or [])
        if func_spec is None:
            text_blocks = [
                str(getattr(block, "text", ""))
                for block in blocks
                if getattr(block, "type", None) == "text"
            ]
            output = "\n".join(text for text in text_blocks if text)
            break
        try:
            tool_uses = [
                block for block in blocks if getattr(block, "type", None) == "tool_use"
            ]
            if not tool_uses:
                raise ValueError("provider returned text instead of the forced tool call")
            matching = [
                block
                for block in tool_uses
                if getattr(block, "name", None) == func_spec.name
            ]
            if not matching:
                names = [getattr(block, "name", "") for block in tool_uses]
                raise ValueError(
                    f"tool name mismatch: expected {func_spec.name}, got {names}"
                )
            candidate = getattr(matching[0], "input", None)
            if not isinstance(candidate, dict):
                raise TypeError("Anthropic tool_use input must be an object")
            output = func_spec.parse_and_validate(candidate)
            break
        except (AttributeError, TypeError, ValueError, jsonschema.ValidationError) as exc:
            protocol_errors.append(
                f"attempt {protocol_attempt}: {type(exc).__name__}: {exc}"
            )
            logger.warning(protocol_errors[-1])
            if protocol_attempt < attempts:
                messages = messages + [
                    {
                        "role": "assistant",
                        "content": "I will correct the structured tool call.",
                    },
                    {"role": "user", "content": func_spec.correction_message(exc)},
                ]
    else:
        raise LLMProtocolError("; ".join(protocol_errors))

    if message is None or output is None:
        raise RuntimeError("Anthropic request did not produce a usable response")

    info = {
        "stop_reason": getattr(message, "stop_reason", None),
        "model": getattr(message, "model", filtered_kwargs.get("model")),
    }

    return output, req_time, in_tokens, out_tokens, info
