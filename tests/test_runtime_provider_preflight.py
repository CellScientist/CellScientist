from types import SimpleNamespace

from launch_scientist_bfts import validate_runtime_environment


def _args(model):
    return SimpleNamespace(
        model_agg_plots=model,
        model_writeup=model,
        model_writeup_small=model,
        model_citation=model,
        model_review=model,
    )


def _clear_provider_environment(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_GEMINI_BASE_URL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_gemini_preflight_uses_gemini_credentials(monkeypatch):
    _clear_provider_environment(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    report = validate_runtime_environment(_args("gemini-3.8-flash"))

    assert report["status"] == "ok"
    assert report["gemini_models"] == ["gemini-3.8-flash"]
    assert report["openai_models"] == []


def test_gemini_preflight_reports_missing_gemini_key(monkeypatch):
    _clear_provider_environment(monkeypatch)

    report = validate_runtime_environment(_args("gemini-3.8-flash"))

    assert report["status"] == "failed"
    assert report["missing"] == ["GEMINI_API_KEY (required by Gemini models)"]


def test_openai_preflight_still_requires_openai_key(monkeypatch):
    _clear_provider_environment(monkeypatch)

    report = validate_runtime_environment(_args("gpt-5.4"))

    assert report["status"] == "failed"
    assert report["missing"] == [
        "OPENAI_API_KEY (required by OpenAI-compatible models)"
    ]


def test_direct_claude_preflight_still_uses_anthropic_credentials(monkeypatch):
    _clear_provider_environment(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    report = validate_runtime_environment(_args("claude-3-7-sonnet"))

    assert report["status"] == "ok"
    assert report["direct_claude_models"] == ["claude-3-7-sonnet"]
    assert report["gemini_models"] == []
    assert report["openai_models"] == []
