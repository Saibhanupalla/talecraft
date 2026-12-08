"""Hybrid LLM client: local Ollama for cheap/fast work, OpenAI for story quality.

Routing (see ``resolve_role``):
- fast      intent parsing + memory compression → Ollama 3B
- compile   world-bible extraction              → Ollama 14B (cached, rare)
- primary   GM narration + NPC dialogue           → OpenAI when a key is set
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from talecraft.config import settings


@dataclass
class Usage:
    """Per-call accounting. Local models cost time; OpenAI calls also cost tokens."""

    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: float = 0.0
    model: str = ""
    provider: str = "ollama"

    @property
    def tokens_per_second(self) -> float:
        if self.duration_ms <= 0:
            return 0.0
        return self.output_tokens / (self.duration_ms / 1000)


_http_client: httpx.Client | None = None
_openai_client: httpx.Client | None = None


def _http() -> httpx.Client:
    global _http_client
    if _http_client is None:
        _http_client = httpx.Client(
            base_url=settings().ollama_host,
            timeout=httpx.Timeout(600.0, connect=10.0),
        )
    return _http_client


def _openai() -> httpx.Client:
    global _openai_client
    cfg = settings()
    if _openai_client is None:
        _openai_client = httpx.Client(
            base_url=cfg.openai_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
    return _openai_client


def stable_system(*stable_blocks: str) -> str:
    """Join system prompt blocks into one byte-stable string.

    Put ONLY stable content here (frozen system prompt, world digest, persona
    sheet). Volatile content (game state, timestamps) belongs in the user
    message, otherwise Ollama's prompt-prefix KV cache is silently invalidated
    and every turn pays full prompt evaluation.
    """
    return "\n\n".join(stable_blocks)


def resolve_role(role: str) -> tuple[str, str]:
    """Return ``(provider, model)`` for a routing role.

    Roles: ``primary`` (GM/cast), ``fast`` (intent/chronicler), ``compile``.
    ``auto`` uses OpenAI for primary when ``OPENAI_API_KEY`` is set, else Ollama.
    """
    cfg = settings()
    if role == "fast":
        return _resolve_provider(cfg.llm_fast_provider, cfg.model_fast, prefer_local=True)
    if role == "compile":
        return _resolve_provider(cfg.llm_compile_provider, cfg.model_primary, prefer_local=True)
    openai_model = cfg.openai_model if cfg.openai_api_key else cfg.model_primary
    return _resolve_provider(cfg.llm_primary_provider, openai_model, prefer_local=False)


def _resolve_provider(spec: str, model: str, *, prefer_local: bool) -> tuple[str, str]:
    cfg = settings()
    spec = (spec or "auto").lower()
    if spec == "ollama":
        return "ollama", model if not model.startswith("gpt-") else cfg.model_primary
    if spec == "openai":
        if cfg.openai_api_key:
            return "openai", cfg.openai_model
        return "ollama", cfg.model_fast if prefer_local else cfg.model_primary
    if prefer_local:
        return "ollama", model
    if cfg.openai_api_key:
        return "openai", cfg.openai_model
    return "ollama", cfg.model_primary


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
        provider="ollama",
    )


def parse_structured[T: BaseModel](
    output_format: type[T],
    *,
    user: str,
    system: str | None = None,
    model: str | None = None,
    role: str | None = None,
    max_tokens: int = 8192,
    retries: int = 2,
) -> tuple[T, Usage]:
    """One-shot structured extraction. Returns (parsed model, usage).

    Local calls use Ollama's schema-constrained decoding. OpenAI calls use
    ``json_object`` plus the Pydantic schema in the user message (reliable with
    dict fields that strict json_schema mode rejects).
    """
    cfg = settings()
    if role is None:
        role = "fast" if model == cfg.model_fast else "primary"
    provider, resolved = resolve_role(role)
    if provider == "ollama" and model:
        resolved = model
    if provider == "openai":
        return _parse_openai(
            output_format,
            user=user,
            system=system,
            model=resolved,
            max_tokens=max_tokens,
            retries=retries,
        )
    return _parse_ollama(
        output_format,
        user=user,
        system=system,
        model=resolved,
        max_tokens=max_tokens,
        retries=retries,
    )


def _parse_ollama[T: BaseModel](
    output_format: type[T],
    *,
    user: str,
    system: str | None,
    model: str,
    max_tokens: int,
    retries: int,
) -> tuple[T, Usage]:
    schema = output_format.model_json_schema()
    payload = {
        "model": model,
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
        usage = _usage_from(data, model)
        try:
            return output_format.model_validate_json(data["message"]["content"]), usage
        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(
        f"Structured output failed validation after {retries + 1} attempts "
        f"({output_format.__name__}, model {model}): {last_error}"
    )


def _parse_openai[T: BaseModel](
    output_format: type[T],
    *,
    user: str,
    system: str | None,
    model: str,
    max_tokens: int,
    retries: int,
) -> tuple[T, Usage]:
    schema = output_format.model_json_schema()
    user_full = (
        user
        + "\n\nRespond with a JSON object matching this schema:\n"
        + json.dumps(schema)
    )
    messages = _messages(user_full, system)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": settings().llm_temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    last_error: Exception | None = None
    usage = Usage(model=model, provider="openai")
    for _ in range(retries + 1):
        t0 = time.perf_counter()
        response = _openai().post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"] or ""
        raw_usage = data.get("usage") or {}
        usage = Usage(
            input_tokens=raw_usage.get("prompt_tokens", 0) or 0,
            output_tokens=raw_usage.get("completion_tokens", 0) or 0,
            duration_ms=(time.perf_counter() - t0) * 1000,
            model=model,
            provider="openai",
        )
        try:
            return output_format.model_validate_json(content), usage
        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        f"That JSON failed validation ({exc}). "
                        "Reply with corrected JSON only."
                    ),
                },
            ]
            payload["messages"] = messages
    raise RuntimeError(
        f"Structured output failed validation after {retries + 1} attempts "
        f"({output_format.__name__}, model {model}): {last_error}"
    )


class StructuredOutputError(RuntimeError):
    """The model's JSON failed validation. ``text`` holds what it produced."""

    def __init__(self, message: str, text: str = "", usage: Usage | None = None):
        super().__init__(message)
        self.text = text
        self.usage = usage or Usage()


def stream_structured[T: BaseModel](
    output_format: type[T],
    *,
    user: str,
    system: str | None = None,
    model: str | None = None,
    role: str | None = None,
    max_tokens: int = 8192,
    on_text: Callable[[str], None],
) -> tuple[T, Usage]:
    """Structured call that streams: ``on_text`` gets the accumulated raw JSON after every
    chunk, so callers can act on fields as soon as they are complete. One attempt only;
    raises StructuredOutputError (with the partial text) if the final JSON is invalid."""
    cfg = settings()
    if role is None:
        role = "fast" if model == cfg.model_fast else "primary"
    provider, resolved = resolve_role(role)
    if provider == "ollama" and model:
        resolved = model
    t0 = time.perf_counter()
    buffer = ""
    usage = Usage(model=resolved, provider=provider)
    if provider == "openai":
        chunks = _stream_openai(output_format, user, system, resolved, max_tokens, usage)
    else:
        chunks = _stream_ollama(output_format, user, system, resolved, max_tokens, usage)
    for chunk in chunks:
        buffer += chunk
        on_text(buffer)
    usage.duration_ms = (time.perf_counter() - t0) * 1000
    try:
        return output_format.model_validate_json(buffer), usage
    except (ValidationError, json.JSONDecodeError) as exc:
        raise StructuredOutputError(
            f"Streamed output failed validation ({output_format.__name__}, model {resolved})",
            text=buffer,
            usage=usage,
        ) from exc


def _stream_ollama(
    output_format: type[BaseModel],
    user: str,
    system: str | None,
    model: str,
    max_tokens: int,
    usage: Usage,
) -> Iterator[str]:
    payload = {
        "model": model,
        "messages": _messages(user, system),
        "stream": True,
        "format": output_format.model_json_schema(),
        "options": _options(max_tokens),
    }
    with _http().stream("POST", "/api/chat", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if chunk := data.get("message", {}).get("content", ""):
                yield chunk
            if data.get("done"):
                usage.input_tokens = data.get("prompt_eval_count", 0) or 0
                usage.output_tokens = data.get("eval_count", 0) or 0
                break


def _stream_openai(
    output_format: type[BaseModel],
    user: str,
    system: str | None,
    model: str,
    max_tokens: int,
    usage: Usage,
) -> Iterator[str]:
    user_full = (
        user
        + "\n\nRespond with a JSON object matching this schema:\n"
        + json.dumps(output_format.model_json_schema())
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": _messages(user_full, system),
        "temperature": settings().llm_temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "stream": True,
    }
    with _openai().stream("POST", "/chat/completions", json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            data = json.loads(data_str)
            raw_usage = data.get("usage") or (data.get("x_groq") or {}).get("usage")
            if raw_usage:
                usage.input_tokens = raw_usage.get("prompt_tokens", 0) or 0
                usage.output_tokens = raw_usage.get("completion_tokens", 0) or 0
            for choice in data.get("choices") or []:
                if chunk := (choice.get("delta") or {}).get("content"):
                    yield chunk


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
    role: str | None = "compile"
    extra: dict[str, Any] = field(default_factory=dict)


def run_many(
    requests: list[StructuredRequest],
    *,
    on_progress: Any = None,
) -> dict[str, BaseModel | str]:
    """Run structured requests sequentially (compilation stays on the compile role)."""
    results: dict[str, BaseModel | str] = {}
    for i, req in enumerate(requests):
        try:
            parsed, usage = parse_structured(
                req.output_format,
                user=req.user,
                system=req.system,
                model=req.model,
                role=req.role or "compile",
                max_tokens=req.max_tokens,
            )
            results[req.custom_id] = parsed
        except Exception as exc:  # noqa: BLE001 - collect per-item failures
            results[req.custom_id] = f"error:{exc}"
            usage = Usage()
        if on_progress:
            on_progress(i + 1, len(requests), req.custom_id, usage)
    return results
