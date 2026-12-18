"""Gemini OpenAI-compatible endpoint selection."""
import os
from urllib.parse import urlsplit
import openai


def create_gemini_client(*, max_retries=2, timeout=180.0):
    from ai_scientist.llm import _load_project_api_environment
    _load_project_api_environment()
    base_url = os.environ.get("GOOGLE_GEMINI_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    elif not urlsplit(base_url).path:
        base_url += "/v1"
    return openai.OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=base_url,
        max_retries=max_retries,
        timeout=timeout,
    )
