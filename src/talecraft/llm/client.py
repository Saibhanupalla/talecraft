"""Local LLM client (Ollama).

Centralizes the local-inference patterns used across Talecraft:
- structured outputs via Ollama's JSON-schema-constrained decoding (``format``)
- streaming narration
- automatic prompt-prefix KV caching: Ollama reuses the KV cache for a stable
  prompt prefix, so the frozen system prompt + world digest is only evaluated
  once per model load. Keep those blocks byte-stable (see ``stable_system``).
- sequential "batch" compilation (the hosted Batches API has no local
  equivalent; offline compilation just iterates, which is free anyway)
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from talecraft.config import settings


@dataclass
class Usage:
    """Per-call accounting. Local models cost time, not dollars."""

    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: float = 0.0
    model: str = ""

    @property
    def tokens_per_second(self) -> float:
        if self.duration_ms <= 0:
            return 0.0
        return self.output_tokens / (self.duration_ms / 1000)


_http_client: httpx.Client | None = None


def _http() -> httpx.Client:
    global _http_client
    if _http_client is None:
        _http_client = httpx.Client(
            base_url=settings().ollama_host,
            timeout=httpx.Timeout(600.0, connect=10.0),
        )
    return _http_client


def stable_system(*stable_blocks: str) -> str:
    """Join system prompt blocks into one byte-stable string.

    Put ONLY stable content here (frozen system prompt, world digest, persona
    sheet). Volatile content (game state, timestamps) belongs in the user
    message, otherwise Ollama's prompt-prefix KV cache is silently invalidated
    and every turn pays full prompt evaluation.
    """
    return "\n\n".join(stable_blocks)


def _messages(user: str, system: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return messages


def _options(max_tokens: int) -> dict[str, Any]:
    cfg = settings()
    return {
        "num_ctx": cfg.llm_num_ctx,
        "num_predict": max_tokens,
        "temperature": cfg.llm_temperature,
    }


def _usage_from(data: dict[str, Any], model: str) -> Usage:
    return Usage(
        input_tokens=data.get("prompt_eval_count", 0) or 0,
        output_tokens=data.get("eval_count", 0) or 0,
        duration_ms=(data.get("total_duration", 0) or 0) / 1e6,
        model=model,
    )


def parse_structured[T: BaseModel](
    output_format: type[T],
    *,
    user: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 8192,
    retries: int = 2,
) -> tuple[T, Usage]:
    """One-shot structured extraction. Returns (parsed model, usage).

    Uses Ollama's schema-constrained decoding, so the raw output is valid JSON
    matching the schema grammar; Pydantic validation catches semantic misses
    (e.g. bad Literal values) and triggers a bounded retry.
    """
    schema = output_format.model_json_schema()
    resolved_model = model or settings().model_primary
    payload = {
        "model": resolved_model,
        "messages": _messages(user, system),
        "stream": False,
        "format": schema,
        "options": _options(max_tokens),
    }
    last_error: Exception | None = None
    for _ in range(retries + 1):
        response = _http().post("/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
        usage = _usage_from(data, resolved_model)
        try:
            return output_format.model_validate_json(data["message"]["content"]), usage
        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(
        f"Structured output failed validation after {retries + 1} attempts "
        f"({output_format.__name__}, model {resolved_model}): {last_error}"
    )


def stream_text(
    *,
    messages: list[dict[str, Any]],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 8192,
) -> Iterator[str]:
    """Stream response text chunks. Caller is responsible for assembling history."""
    all_messages = list(messages)
    if system:
        all_messages.insert(0, {"role": "system", "content": system})
    payload = {
        "model": model or settings().model_primary,
        "messages": all_messages,
        "stream": True,
        "options": _options(max_tokens),
    }
    with _http().stream("POST", "/api/chat", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            chunk = data.get("message", {}).get("content", "")
            if chunk:
                yield chunk
            if data.get("done"):
                break


@dataclass
class StructuredRequest:
    """A deferred structured call, for offline compilation passes."""

    custom_id: str
    output_format: type[BaseModel]
    user: str
    system: str | None = None
    model: str | None = None
    max_tokens: int = 8192
    extra: dict[str, Any] = field(default_factory=dict)


def run_many(
    requests: list[StructuredRequest],
    *,
    on_progress: Any = None,
) -> dict[str, BaseModel | str]:
    """Run structured requests sequentially against the local model.

    Returns {custom_id: parsed model | "error:<message>"}. Sequential is the
    right call locally: Ollama serializes requests per model anyway, and the
    KV cache stays warm across same-system-prompt calls.
    """
    results: dict[str, BaseModel | str] = {}
    for i, req in enumerate(requests):
        try:
            parsed, usage = parse_structured(
                req.output_format,
                user=req.user,
                system=req.system,
                model=req.model,
                max_tokens=req.max_tokens,
            )
            results[req.custom_id] = parsed
        except Exception as exc:  # noqa: BLE001 - collect per-item failures
            results[req.custom_id] = f"error:{exc}"
            usage = Usage()
        if on_progress:
            on_progress(i + 1, len(requests), req.custom_id, usage)
    return results
