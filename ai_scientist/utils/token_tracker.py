from functools import wraps
from typing import Any, Dict, List, Mapping, Optional
import tiktoken
from collections import defaultdict
import asyncio
from datetime import date, datetime, timezone
import logging
import time

from ai_scientist.observability import record_llm_call


class TokenTracker:
    def __init__(self):
        """
        Token counts for prompt, completion, reasoning, and cached.
        Reasoning tokens are included in completion tokens.
        Cached tokens are included in prompt tokens.
        Also tracks prompts, responses, and timestamps.
        We assume we get these from the LLM response, and we don't count
        the tokens by ourselves.
        """
        self.token_counts = defaultdict(
            lambda: {"prompt": 0, "completion": 0, "reasoning": 0, "cached": 0}
        )
        self.interactions = defaultdict(list)

        self.MODEL_PRICES = {
            "gpt-4o-2024-11-20": {
                "prompt": 2.5 / 1000000,  # $2.50 per 1M tokens
                "cached": 1.25 / 1000000,  # $1.25 per 1M tokens
                "completion": 10 / 1000000,  # $10.00 per 1M tokens
            },
            "gpt-4o-2024-08-06": {
                "prompt": 2.5 / 1000000,  # $2.50 per 1M tokens
                "cached": 1.25 / 1000000,  # $1.25 per 1M tokens
                "completion": 10 / 1000000,  # $10.00 per 1M tokens
            },
            "gpt-4o-2024-05-13": {  # this ver does not support cached tokens
                "prompt": 5.0 / 1000000,  # $5.00 per 1M tokens
                "completion": 15 / 1000000,  # $15.00 per 1M tokens
            },
            "gpt-4o-mini-2024-07-18": {
                "prompt": 0.15 / 1000000,  # $0.15 per 1M tokens
                "cached": 0.075 / 1000000,  # $0.075 per 1M tokens
                "completion": 0.6 / 1000000,  # $0.60 per 1M tokens
            },
            "o1-2024-12-17": {
                "prompt": 15 / 1000000,  # $15.00 per 1M tokens
                "cached": 7.5 / 1000000,  # $7.50 per 1M tokens
                "completion": 60 / 1000000,  # $60.00 per 1M tokens
            },
            "o1-preview-2024-09-12": {
                "prompt": 15 / 1000000,  # $15.00 per 1M tokens
                "cached": 7.5 / 1000000,  # $7.50 per 1M tokens
                "completion": 60 / 1000000,  # $60.00 per 1M tokens
            },
            "o3-mini-2025-01-31": {
                "prompt": 1.1 / 1000000,  # $1.10 per 1M tokens
                "cached": 0.55 / 1000000,  # $0.55 per 1M tokens
                "completion": 4.4 / 1000000,  # $4.40 per 1M tokens
            },
        }

    def add_tokens(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        cached_tokens: int,
    ):
        self.token_counts[model]["prompt"] += prompt_tokens
        self.token_counts[model]["completion"] += completion_tokens
        self.token_counts[model]["reasoning"] += reasoning_tokens
        self.token_counts[model]["cached"] += cached_tokens

    def add_interaction(
        self,
        model: str,
        system_message: str,
        prompt: str,
        response: str,
        timestamp: datetime | date | str | int | float,
    ):
        """Record a single interaction with the model."""
        if isinstance(timestamp, (datetime, date)):
            timestamp = timestamp.isoformat()
        self.interactions[model].append(
            {
                "system_message": system_message,
                "prompt": prompt,
                "response": response,
                "timestamp": timestamp,
            }
        )

    def get_interactions(self, model: Optional[str] = None) -> Dict[str, List[Dict]]:
        """Get JSON-serializable interactions, optionally filtered by model."""
        if model:
            interactions = {model: self.interactions[model]}
        else:
            interactions = dict(self.interactions)
        return _json_compatible(interactions)

    def reset(self):
        """Reset all token counts and interactions."""
        self.token_counts = defaultdict(
            lambda: {"prompt": 0, "completion": 0, "reasoning": 0, "cached": 0}
        )
        self.interactions = defaultdict(list)
        # self._encoders = {}

    def calculate_cost(self, model: str) -> float:
        """Calculate the cost for a specific model based on token usage."""
        if model not in self.MODEL_PRICES:
            logging.warning(f"Price information not available for model {model}")
            return 0.0

        prices = self.MODEL_PRICES[model]
        tokens = self.token_counts[model]

        # Calculate cost for prompt and completion tokens
        if "cached" in prices:
            prompt_cost = (tokens["prompt"] - tokens["cached"]) * prices["prompt"]
            cached_cost = tokens["cached"] * prices["cached"]
        else:
            prompt_cost = tokens["prompt"] * prices["prompt"]
            cached_cost = 0
        completion_cost = tokens["completion"] * prices["completion"]

        return prompt_cost + cached_cost + completion_cost

    def get_summary(self) -> Dict[str, Dict[str, int]]:
        # return dict(self.token_counts)
        """Get summary of token usage and costs for all models."""
        summary = {}
        for model, tokens in self.token_counts.items():
            summary[model] = {
                "tokens": tokens.copy(),
                "cost (USD)": self.calculate_cost(model),
            }
        return summary


# Global token tracker instance
token_tracker = TokenTracker()


def _json_compatible(value: Any) -> Any:
    """Convert legacy tracker values to JSON-native types without losing timestamps."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def record_llm_response(
    result: Any,
    *,
    model: str | None,
    provider: str,
    request: Any,
    system_message: Any,
    prompt: Any,
    duration_s: float,
) -> None:
    """Persist a provider response and update the legacy in-memory token view."""
    usage = _field(result, "usage")
    recorded_model = str(_field(result, "model") or model or "unknown")
    if usage is not None:
        prompt_tokens = int(
            _field(usage, "prompt_tokens", _field(usage, "input_tokens", 0)) or 0
        )
        completion_tokens = int(
            _field(usage, "completion_tokens", _field(usage, "output_tokens", 0))
            or 0
        )
        completion_details = _field(usage, "completion_tokens_details", {}) or {}
        prompt_details = _field(usage, "prompt_tokens_details", {}) or {}
        reasoning_tokens = int(_field(completion_details, "reasoning_tokens", 0) or 0)
        cached_tokens = int(
            _field(
                usage,
                "cached_tokens",
                _field(
                    usage,
                    "cache_read_input_tokens",
                    _field(prompt_details, "cached_tokens", 0),
                ),
            )
            or 0
        )
        token_tracker.add_tokens(
            recorded_model,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            cached_tokens,
        )

    try:
        message = _field(_field(result, "choices", [])[0], "message", {})
        response_text = _field(message, "content", "") or ""
    except (AttributeError, IndexError, KeyError, TypeError):
        try:
            response_text = _field(_field(result, "content", [])[0], "text", "") or ""
        except (IndexError, KeyError, TypeError):
            response_text = str(result)
    token_tracker.add_interaction(
        recorded_model,
        str(system_message),
        str(prompt),
        str(response_text),
        datetime.now(timezone.utc),
    )
    record_llm_call(
        model=recorded_model,
        provider=provider,
        request=request,
        response=result,
        usage=usage,
        duration_s=duration_s,
    )


def track_token_usage(func):
    def record_result(result, args, kwargs, duration_s):
        """Track both standard and provider-specific usage objects safely."""
        record_llm_response(
            result,
            model=kwargs.get("model"),
            provider="decorated_client",
            request={
                "system_message": kwargs.get("system_message", ""),
                "prompt": kwargs.get("prompt", ""),
            },
            system_message=kwargs.get("system_message", ""),
            prompt=kwargs.get("prompt", ""),
            duration_s=duration_s,
        )

    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        started = time.perf_counter()
        result = await func(*args, **kwargs)
        record_result(result, args, kwargs, time.perf_counter() - started)
        return result

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        started = time.perf_counter()
        result = func(*args, **kwargs)
        record_result(result, args, kwargs, time.perf_counter() - started)
        return result

    return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
