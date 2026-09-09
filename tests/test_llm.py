"""LLM routing helpers — no network calls."""

from talecraft.config import settings
from talecraft.llm.client import resolve_role


def test_fast_and_compile_stay_on_ollama(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings.cache_clear()
    try:
        assert resolve_role("fast")[0] == "ollama"
        assert resolve_role("compile")[0] == "ollama"
    finally:
        settings.cache_clear()


def test_primary_uses_openai_when_key_present(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_PRIMARY_PROVIDER", "auto")
    settings.cache_clear()
    try:
        provider, model = resolve_role("primary")
        assert provider == "openai"
        assert "gpt" in model
    finally:
        settings.cache_clear()


def test_primary_falls_back_to_ollama_without_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LLM_PRIMARY_PROVIDER", "openai")
    settings.cache_clear()
    try:
        provider, _model = resolve_role("primary")
        assert provider == "ollama"
    finally:
        settings.cache_clear()
