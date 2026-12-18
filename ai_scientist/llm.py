import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any
from ai_scientist.utils.token_tracker import record_llm_response, track_token_usage

import anthropic
import backoff
import openai
from ai_scientist.tools.registry import ToolLoopResult, ToolRegistry

MAX_NUM_TOKENS = 20000
GEMINI_MAX_NUM_TOKENS = 40000

CUSTOM_OPENAI_MODELS = [
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
]


def _load_project_api_environment() -> None:
    """Load the repository's existing API configuration for direct launches.

    Shell wrappers still export the environment explicitly.  Python entrypoints
    and their subprocesses, however, are also supported directly; in that case
    load only variables that are not already set by the caller.  This keeps a
    resume command self-contained without replacing an intentional override.
    """
    candidates = []
    configured = os.environ.get("AI_SCIENTIST_ENV_FILE")
    if configured:
        candidates.append(Path(configured).expanduser())
    module_root = Path(__file__).resolve()
    candidates.extend(
        [
            module_root.parents[1] / ".env",
        ]
    )
    env_path = next((path for path in candidates if path.is_file()), None)
    if env_path is None:
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        try:
            parsed = shlex.split(raw_value, comments=True)
            value = parsed[0] if parsed else ""
        except ValueError:
            value = raw_value.strip().strip("\"'")
        os.environ[key] = value
    if os.environ.get("OPENAI_API_BASE") and not os.environ.get("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = os.environ["OPENAI_API_BASE"]

AVAILABLE_LLMS = [
    *CUSTOM_OPENAI_MODELS,
    "claude-3-5-sonnet-20240620",
    "claude-3-5-sonnet-20241022",
    # OpenAI models
    # Project-configured OpenAI-compatible frontier model used by the default
    # launch wrappers.  It must remain outside CUSTOM_OPENAI_MODELS, which is
    # reserved for Claude models routed through ANTHROPIC_BASE_URL.
    "gpt-5.6-sol",
    "gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "gpt-4o",
    "gpt-4o-2024-05-13",
    "gpt-4o-2024-08-06",
    "gpt-4.1",
    "gpt-4.1-2025-04-14",
    "gpt-4.1-mini",
    "gpt-4.1-mini-2025-04-14",
    "o1",
    "o1-2024-12-17",
    "o1-preview-2024-09-12",
    "o1-mini",
    "o1-mini-2024-09-12",
    "o3-mini",
    "o3-mini-2025-01-31",
    # DeepSeek Models
    "deepseek-coder-v2-0724",
    "deepcoder-14b",
    # Llama 3 models
    "llama3.1-405b",
    # Anthropic Claude models via Amazon Bedrock
    "bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
    "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
    "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
    "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
    "bedrock/anthropic.claude-3-opus-20240229-v1:0",
    # Anthropic Claude models Vertex AI
    "vertex_ai/claude-3-opus@20240229",
    "vertex_ai/claude-3-5-sonnet@20240620",
    "vertex_ai/claude-3-5-sonnet@20241022",
    "vertex_ai/claude-3-sonnet@20240229",
    "vertex_ai/claude-3-haiku@20240307",
    # Google Gemini models
    "gemini-3.8-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-preview-04-17",
    "gemini-2.5-pro-preview-03-25",
    # GPT-OSS models via Ollama
    "ollama/gpt-oss:20b",
    "ollama/gpt-oss:120b",
    # Qwen models via Ollama
    "ollama/qwen3:8b",
    "ollama/qwen3:32b",
    "ollama/qwen3:235b",

    "ollama/qwen2.5vl:8b",
    "ollama/qwen2.5vl:32b",

    "ollama/qwen3-coder:70b",
    "ollama/qwen3-coder:480b",

    # Deepseek models via Ollama
    "ollama/deepseek-r1:8b",
    "ollama/deepseek-r1:32b",
    "ollama/deepseek-r1:70b",
    "ollama/deepseek-r1:671b",
]


# Get N responses from a single message, used for ensembling.
@backoff.on_exception(
    backoff.expo,
    (
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.InternalServerError,
        anthropic.RateLimitError,
    ),
    max_tries=6,
    max_value=30,
)
def get_batch_responses_from_llm(
    prompt,
    client,
    model,
    system_message,
    print_debug=False,
    msg_history=None,
    temperature=0.7,
    n_responses=1,
) -> tuple[list[str], list[list[dict[str, Any]]]]:
    msg = prompt
    request_started = time.perf_counter()
    response = None
    if msg_history is None:
        msg_history = []

    if model in CUSTOM_OPENAI_MODELS:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
        )
        content = [choice.message.content for choice in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": item}]
            for item in content
        ]
    elif model.startswith("ollama/"):
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model.replace("ollama/", ""),
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
        )
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
    elif "gpt" in model:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
            seed=0,
        )
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
    elif model == "deepseek-coder-v2-0724":
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model="deepseek-coder",
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
        )
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
    elif model == "llama-3-1-405b-instruct":
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model="meta-llama/llama-3.1-405b-instruct",
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
        )
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
    elif 'gemini' in model:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=GEMINI_MAX_NUM_TOKENS,
            n=n_responses,
            stop=None,
        )
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}] for c in content
        ]
    else:
        content, new_msg_history = [], []
        for _ in range(n_responses):
            c, hist = get_response_from_llm(
                msg,
                client,
                model,
                system_message,
                print_debug=False,
                msg_history=None,
                temperature=temperature,
            )
            content.append(c)
            new_msg_history.append(hist)

    if response is not None:
        provider = (
            "anthropic"
            if "claude" in model and model not in CUSTOM_OPENAI_MODELS
            else "openai_compatible"
        )
        record_llm_response(
            response,
            model=model,
            provider=provider,
            request={
                "system_message": system_message,
                "prompt": msg,
                "previous_messages": msg_history,
                "temperature": temperature,
                "n_responses": n_responses,
            },
            system_message=system_message,
            prompt=msg,
            duration_s=time.perf_counter() - request_started,
        )

    if print_debug:
        # Just print the first one.
        print()
        print("*" * 20 + " LLM START " + "*" * 20)
        for j, msg in enumerate(new_msg_history[0]):
            print(f'{j}, {msg["role"]}: {msg["content"]}')
        print(content)
        print("*" * 21 + " LLM END " + "*" * 21)
        print()

    return content, new_msg_history


@track_token_usage
def make_llm_call(client, model, temperature, system_message, prompt):
    if model.startswith("ollama/"):
        return client.chat.completions.create(
            model=model.replace("ollama/", ""),
            messages=[
                {"role": "system", "content": system_message},
                *prompt,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
    elif "gpt" in model:
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *prompt,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
            seed=0,
        )
    elif "o1" in model or "o3" in model:
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": system_message},
                *prompt,
            ],
            temperature=1,
            n=1,
            seed=0,
        )
    
    else:
        raise ValueError(f"Model {model} not supported.")


@backoff.on_exception(
    backoff.expo,
    (
        openai.RateLimitError,
        openai.APITimeoutError,
        openai.InternalServerError,
        anthropic.RateLimitError,
    ),
    max_tries=6,
    max_value=30,
)
def get_response_from_llm(
    prompt,
    client,
    model,
    system_message,
    print_debug=False,
    msg_history=None,
    temperature=0.7,
) -> tuple[str, list[dict[str, Any]]]:
    msg = prompt
    request_started = time.perf_counter()
    if msg_history is None:
        msg_history = []

    if model in CUSTOM_OPENAI_MODELS:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [
            {"role": "assistant", "content": content}
        ]
    elif "claude" in model:
        new_msg_history = msg_history + [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": msg,
                    }
                ],
            }
        ]
        response = client.messages.create(
            model=model,
            max_tokens=MAX_NUM_TOKENS,
            temperature=temperature,
            system=system_message,
            messages=new_msg_history,
        )
        # response = make_llm_call(client, model, temperature, system_message=system_message, prompt=new_msg_history)
        content = response.content[0].text
        new_msg_history = new_msg_history + [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": content,
                    }
                ],
            }
        ]
    elif model.startswith("ollama/"):
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model.replace("ollama/", ""),
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif "gpt" in model:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = make_llm_call(
            client,
            model,
            temperature,
            system_message=system_message,
            prompt=new_msg_history,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif "o1" in model or "o3" in model:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = make_llm_call(
            client,
            model,
            temperature,
            system_message=system_message,
            prompt=new_msg_history,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model == "deepseek-coder-v2-0724":
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model="deepseek-coder",
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model == "deepcoder-14b":
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        try:
            response = client.chat.completions.create(
                model="agentica-org/DeepCoder-14B-Preview",
                messages=[
                    {"role": "system", "content": system_message},
                    *new_msg_history,
                ],
                temperature=temperature,
                max_tokens=MAX_NUM_TOKENS,
                n=1,
                stop=None,
            )
            content = response.choices[0].message.content
        except Exception:
            # Fallback to direct API call if OpenAI client doesn't work with HuggingFace
            import requests
            headers = {
                "Authorization": f"Bearer {os.environ['HUGGINGFACE_API_KEY']}",
                "Content-Type": "application/json"
            }
            payload = {
                "inputs": {
                    "system": system_message,
                    "messages": [{"role": m["role"], "content": m["content"]} for m in new_msg_history]
                },
                "parameters": {
                    "temperature": temperature,
                    "max_new_tokens": MAX_NUM_TOKENS,
                    "return_full_text": False
                }
            }
            response = requests.post(
                "https://api-inference.huggingface.co/models/agentica-org/DeepCoder-14B-Preview",
                headers=headers,
                json=payload
            )
            if response.status_code == 200:
                content = response.json()["generated_text"]
            else:
                raise ValueError(f"Error from HuggingFace API: {response.text}")

        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif model in ["meta-llama/llama-3.1-405b-instruct", "llama-3-1-405b-instruct"]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model="meta-llama/llama-3.1-405b-instruct",
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=MAX_NUM_TOKENS,
            n=1,
            stop=None,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    elif 'gemini' in model:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                *new_msg_history,
            ],
            temperature=temperature,
            max_tokens=GEMINI_MAX_NUM_TOKENS,
            n=1,
        )
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]
    else:
        raise ValueError(f"Model {model} not supported.")

    # GPT/o-series calls use make_llm_call(), which is already decorated for
    # archival. Other branches call provider clients directly.
    if not ("gpt" in model or "o1" in model or "o3" in model):
        provider = "anthropic" if "claude" in model and model not in CUSTOM_OPENAI_MODELS else "openai_compatible"
        record_llm_response(
            response,
            model=model,
            provider=provider,
            request={
                "system_message": system_message,
                "prompt": msg,
                "previous_messages": msg_history,
            },
            system_message=system_message,
            prompt=msg,
            duration_s=time.perf_counter() - request_started,
        )

    if print_debug:
        print()
        print("*" * 20 + " LLM START " + "*" * 20)
        for j, msg in enumerate(new_msg_history):
            print(f'{j}, {msg["role"]}: {msg["content"]}')
        print(content)
        print("*" * 21 + " LLM END " + "*" * 21)
        print()

    return content, new_msg_history


def get_response_from_llm_with_tools(
    prompt: str,
    client: Any,
    model: str,
    system_message: str,
    registry: ToolRegistry,
    print_debug: bool = False,
    msg_history: list[dict[str, Any]] | None = None,
    temperature: float = 0.7,
    max_tool_rounds: int = 8,
    terminal_tools: tuple[str, ...] = (),
    required_tool_names: tuple[str, ...] = (),
    required_tool_arguments: dict[str, dict[str, Any]] | None = None,
    final_tool_name: str | None = None,
    final_tool_start_round: int | None = None,
    max_tokens: int | None = None,
) -> tuple[Any, list[dict[str, Any]], ToolLoopResult]:
    """Call an LLM using provider-native tools and execute every tool call.

    OpenAI-compatible models use Chat Completions ``tool_calls``. Native
    Anthropic models use ``tool_use``/``tool_result`` blocks. The returned
    history intentionally excludes the OpenAI system message, matching
    :func:`get_response_from_llm`, so callers can switch protocols safely.
    """
    history = list(msg_history or [])
    history.append({"role": "user", "content": prompt})

    is_native_anthropic = model.startswith("claude-") and model not in CUSTOM_OPENAI_MODELS
    if is_native_anthropic:
        result = registry.run_anthropic_loop(
            client=client,
            model=model,
            messages=history,
            system_message=system_message,
            max_rounds=max_tool_rounds,
            terminal_tools=terminal_tools,
            required_tool_names=required_tool_names,
            required_tool_arguments=required_tool_arguments,
            final_tool_name=final_tool_name,
            final_tool_start_round=final_tool_start_round,
            temperature=temperature,
            max_tokens=max_tokens or MAX_NUM_TOKENS,
        )
    else:
        api_model = model.replace("ollama/", "") if model.startswith("ollama/") else model
        request_kwargs: dict[str, Any] = {}
        if "o1" in model or "o3" in model:
            request_kwargs["max_completion_tokens"] = MAX_NUM_TOKENS
            request_temperature = None
        else:
            request_temperature = temperature
        openai_messages = [{"role": "system", "content": system_message}, *history]
        result = registry.run_openai_loop(
            client=client,
            model=api_model,
            messages=openai_messages,
            max_rounds=max_tool_rounds,
            terminal_tools=terminal_tools,
            required_tool_names=required_tool_names,
            required_tool_arguments=required_tool_arguments,
            final_tool_name=final_tool_name,
            final_tool_start_round=final_tool_start_round,
            temperature=request_temperature,
            max_tokens=None if request_kwargs else (max_tokens or MAX_NUM_TOKENS),
            **request_kwargs,
        )

    if print_debug:
        print()
        print("*" * 20 + " LLM TOOL LOOP START " + "*" * 20)
        for index, message in enumerate(result.messages):
            print(f"{index}, {message.get('role')}: {message.get('content', message)}")
        print(f"output={result.output!r}; rounds={result.rounds}; terminal={result.terminal_tool}")
        print("*" * 22 + " LLM TOOL LOOP END " + "*" * 22)
        print()

    if is_native_anthropic:
        returned_history = result.messages
    else:
        returned_history = [message for message in result.messages if message.get("role") != "system"]
    return result.output, returned_history, result


def extract_json_between_markers(llm_output: str) -> dict | None: 
    # Regular expression pattern to find JSON content between ```json and ```
    json_pattern = r"```json(.*?)```"
    matches = re.findall(json_pattern, llm_output, re.DOTALL)

    if not matches:
        # Fallback: Try to find any JSON-like content in the output
        json_pattern = r"\{.*?\}"
        matches = re.findall(json_pattern, llm_output, re.DOTALL)

    for json_string in matches:
        json_string = json_string.strip()
        try:
            parsed_json = json.loads(json_string)
            return parsed_json
        except json.JSONDecodeError:
            # Attempt to fix common JSON issues
            try:
                # Remove invalid control characters
                json_string_clean = re.sub(r"[\x00-\x1F\x7F]", "", json_string)
                parsed_json = json.loads(json_string_clean)
                return parsed_json
            except json.JSONDecodeError:
                continue  # Try next match

    return None  # No valid JSON found


def create_client(model) -> tuple[Any, str]:
    _load_project_api_environment()
    if model in CUSTOM_OPENAI_MODELS:
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
        if not base_url:
            raise ValueError("ANTHROPIC_BASE_URL is required for custom Claude models")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        # Keep ideation on the same finite network contract as tree search.
        # Outer idea/runtime retry loops own retries; the SDK client must not
        # silently wait for its much longer default timeout.
        default_request_timeout = 600.0 if model == "claude-opus-5" else 180.0
        try:
            request_timeout = float(
                os.environ.get(
                    "AI_SCIENTIST_LLM_READ_TIMEOUT_S", default_request_timeout
                )
            )
        except ValueError:
            request_timeout = default_request_timeout
        try:
            connect_timeout = float(
                os.environ.get("AI_SCIENTIST_LLM_CONNECT_TIMEOUT_S", "10")
            )
        except ValueError:
            connect_timeout = 10.0
        import httpx
        print(f"Using custom OpenAI-compatible API with model {model}.")
        return (
            openai.OpenAI(
                api_key=os.environ.get("ANTHROPIC_API_KEY"),
                base_url=base_url,
                timeout=httpx.Timeout(
                    timeout=request_timeout, connect=connect_timeout
                ),
                max_retries=0,
            ),
            model,
        )
    elif model.startswith("claude-"):
        print(f"Using Anthropic API with model {model}.")
        return anthropic.Anthropic(), model
    elif model.startswith("bedrock") and "claude" in model:
        client_model = model.split("/")[-1]
        print(f"Using Amazon Bedrock with model {client_model}.")
        return anthropic.AnthropicBedrock(), client_model
    elif model.startswith("vertex_ai") and "claude" in model:
        client_model = model.split("/")[-1]
        print(f"Using Vertex AI with model {client_model}.")
        return anthropic.AnthropicVertex(), client_model
    elif model.startswith("ollama/"):
        print(f"Using Ollama with model {model}.")
        return openai.OpenAI(
            api_key=os.environ.get("OLLAMA_API_KEY", ""),
            base_url="http://localhost:11434/v1",
        ), model
    elif "gpt" in model:
        print(f"Using OpenAI API with model {model}.")
        return openai.OpenAI(), model
    elif "o1" in model or "o3" in model:
        print(f"Using OpenAI API with model {model}.")
        return openai.OpenAI(), model
    elif model == "deepseek-coder-v2-0724":
        print(f"Using OpenAI API with {model}.")
        return (
            openai.OpenAI(
                api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url="https://api.deepseek.com",
            ),
            model,
        )
    elif model == "deepcoder-14b":
        print(f"Using HuggingFace API with {model}.")
        # Using OpenAI client with HuggingFace API
        if "HUGGINGFACE_API_KEY" not in os.environ:
            raise ValueError("HUGGINGFACE_API_KEY environment variable not set")
        return (
            openai.OpenAI(
                api_key=os.environ["HUGGINGFACE_API_KEY"],
                base_url="https://api-inference.huggingface.co/models/agentica-org/DeepCoder-14B-Preview",
            ),
            model,
        )
    elif model == "llama3.1-405b":
        print(f"Using OpenAI API with {model}.")
        return (
            openai.OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url="https://openrouter.ai/api/v1",
            ),
            "meta-llama/llama-3.1-405b-instruct",
        )
    elif 'gemini' in model:
        print(f"Using Gemini OpenAI-compatible API with {model}.")
        from ai_scientist.gemini_client import create_gemini_client
        return create_gemini_client(), model
    else:
        raise ValueError(f"Model {model} not supported.")
