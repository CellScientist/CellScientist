import json
import logging
import os
import time

from .utils import (
    FunctionSpec,
    LLMProtocolError,
    OutputType,
    backoff_create,
    opt_messages_to_list,
    parse_json_response,
)
from funcy import notnone, once, select_values
import openai
import jsonschema
from rich import print
from ai_scientist.observability import record_llm_call

logger = logging.getLogger("ai-scientist")

CUSTOM_OPENAI_MODELS = {
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
}

LLM_CONNECT_TIMEOUT_S = 10.0
LLM_READ_TIMEOUT_S = 180.0


OPENAI_TIMEOUT_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)

def get_ai_client(model: str, max_retries=2) -> openai.OpenAI:
    if model in CUSTOM_OPENAI_MODELS:
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
        if not base_url:
            raise ValueError("ANTHROPIC_BASE_URL is required for custom Claude models")
        if not base_url.endswith("/v1"):
            base_url += "/v1"

        # Add debug logging for actual HTTP requests
        import httpx
        def log_request(request: httpx.Request):
            print(f"[DEBUG_REQ] Method: {request.method}, URL: {request.url}", flush=True)
            if request.content:
                try:
                    import json
                    body = json.loads(request.content)
                    print(f"[DEBUG_REQ] Body keys: {list(body.keys())}", flush=True)
                    print(f"[DEBUG_REQ] Messages count: {len(body.get('messages', []))}", flush=True)
                    if 'messages' in body and body['messages']:
                        print(f"[DEBUG_REQ] First message role: {body['messages'][0].get('role')}", flush=True)
                        print(f"[DEBUG_REQ] First message content length: {len(str(body['messages'][0].get('content', '')))}", flush=True)
                except Exception as e:
                    print(f"[DEBUG_REQ] Body parse error: {e}", flush=True)

        default_read_timeout = 600.0 if model == "claude-opus-5" else LLM_READ_TIMEOUT_S
        try:
            read_timeout = float(
                os.environ.get("AI_SCIENTIST_LLM_READ_TIMEOUT_S", default_read_timeout)
            )
        except (TypeError, ValueError):
            read_timeout = default_read_timeout
        http_client = httpx.Client(
            timeout=httpx.Timeout(
                timeout=max(1.0, read_timeout),
                connect=LLM_CONNECT_TIMEOUT_S,
            ),
            event_hooks={"request": [log_request]},
        )

        client = openai.OpenAI(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            base_url=base_url,
            max_retries=max_retries,
            http_client=http_client,
        )
    elif model.startswith("gemini"):
        from ai_scientist.gemini_client import create_gemini_client
        client = create_gemini_client(max_retries=max_retries, timeout=LLM_READ_TIMEOUT_S)
    elif model.startswith("ollama/"):
        client = openai.OpenAI(
            base_url="http://localhost:11434/v1", 
            max_retries=max_retries
        )
    else:
        client = openai.OpenAI(max_retries=max_retries)
    return client


def query(
    system_message: str | None,
    user_message: str | None,
    func_spec: FunctionSpec | None = None,
    **model_kwargs,
) -> tuple[OutputType, float, int, int, dict]:
    client = get_ai_client(model_kwargs.get("model"), max_retries=0)
    filtered_kwargs: dict = select_values(notnone, model_kwargs)  # type: ignore

    messages = opt_messages_to_list(system_message, user_message)

    # Defensive: ensure messages is non-empty
    if not messages:
        logger.error(f"Empty messages in query call: system_message={system_message!r}, user_message={user_message!r}")
        raise ValueError("query() called with both system_message and user_message empty/None. At least one must be provided.")

    # Debug: log what we're about to send
    logger.debug(f"Sending request: model={filtered_kwargs.get('model')}, messages_count={len(messages)}, first_message_role={messages[0]['role'] if messages else 'N/A'}")

    if func_spec is not None:
        tool_spec = func_spec.as_openai_tool_dict
        if str(filtered_kwargs.get("model", "")).casefold().startswith("gemini"):
            from ai_scientist.tools.registry import gemini_compatible_tool
            tool_spec = gemini_compatible_tool(tool_spec)
        filtered_kwargs["tools"] = [tool_spec]
        # force the model to use the function
        filtered_kwargs["tool_choice"] = (
            "required" if str(filtered_kwargs.get("model", "")).casefold().startswith("gemini")
            else func_spec.openai_tool_choice_dict
        )

    if filtered_kwargs.get("model", "").startswith("ollama/"):
       filtered_kwargs["model"] = filtered_kwargs["model"].replace("ollama/", "")

    req_time = 0.0
    in_tokens = 0
    out_tokens = 0
    completion = None
    output = None
    protocol_errors = []
    attempts = 3 if func_spec is not None else 1
    for protocol_attempt in range(1, attempts + 1):
        t0 = time.time()
        request_kwargs = dict(filtered_kwargs)
        try:
            completion = backoff_create(
                client.chat.completions.create,
                OPENAI_TIMEOUT_EXCEPTIONS,
                messages=messages,
                **request_kwargs,
            )
        except openai.BadRequestError:
            named_choice = request_kwargs.get("tool_choice")
            if func_spec is None or not isinstance(named_choice, dict):
                raise
            # Some OpenAI-compatible gateways implement tools and the
            # standard `required` mode but reject a named tool_choice. Only
            # one tool is exposed here, so `required` preserves the exact
            # function contract while remaining gateway-compatible.
            request_kwargs["tool_choice"] = "required"
            completion = backoff_create(
                client.chat.completions.create,
                OPENAI_TIMEOUT_EXCEPTIONS,
                messages=messages,
                **request_kwargs,
            )
            filtered_kwargs["tool_choice"] = "required"
        duration = time.time() - t0
        req_time += duration
        usage = getattr(completion, "usage", None)
        in_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        record_llm_call(
            model=str(filtered_kwargs.get("model", "unknown")),
            provider="openai_compatible",
            request={
                "messages": messages,
                "parameters": request_kwargs,
                "protocol_attempt": protocol_attempt,
            },
            response=completion,
            usage=usage,
            duration_s=duration,
        )
        choice = completion.choices[0]
        if func_spec is None:
            output = choice.message.content
            break
        try:
            calls = choice.message.tool_calls
            if not calls:
                if (str(filtered_kwargs.get("model", "")).casefold().startswith("gemini")
                        and getattr(choice, "finish_reason", None) == "stop"
                        and not getattr(choice.message, "refusal", None)):
                    output = func_spec.parse_and_validate(parse_json_response(choice.message.content))
                    break
                raise ValueError("provider returned text instead of the forced tool call")
            if calls[0].function.name != func_spec.name:
                raise ValueError(
                    f"tool name mismatch: expected {func_spec.name}, got {calls[0].function.name}"
                )
            print(f"[cyan]Raw func call response: {choice}[/cyan]")
            output = func_spec.parse_and_validate(calls[0].function.arguments)
            break
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError, jsonschema.ValidationError) as exc:
            protocol_errors.append(f"attempt {protocol_attempt}: {type(exc).__name__}: {exc}")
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

    if completion is None:
        raise RuntimeError("LLM request did not produce a completion")

    info = {
        "system_fingerprint": completion.system_fingerprint,
        "model": completion.model,
        "created": completion.created,
    }

    return output, req_time, in_tokens, out_tokens, info
