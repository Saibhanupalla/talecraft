"""Anthropic client wrapper.

Centralizes the Claude API patterns used across Talecraft:
- prompt caching (stable prefix blocks with a cache_control breakpoint)
- structured outputs via ``client.messages.parse`` (Pydantic)
- streaming narration
- Batches API for offline chapter-scale extraction (50% cost)
"""

import json
import time
from collections.abc import Iterable, Iterator
from functools import lru_cache
from typing import Any

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from pydantic import BaseModel

from talecraft.config import settings


@lru_cache
def get_client() -> anthropic.Anthropic:
    cfg = settings()
    return anthropic.Anthropic(api_key=cfg.anthropic_api_key or None)


def cached_system(*stable_blocks: str, ttl: str | None = None) -> list[dict[str, Any]]:
    """Build a system prompt as content blocks with a cache breakpoint on the last one.

    Put ONLY stable, byte-identical content here (frozen system prompt, world bible).
    Volatile content (game state, timestamps) belongs in the user messages after
    the breakpoint, otherwise the prefix cache is silently invalidated.
    """
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text} for text in stable_blocks]
    if blocks:
        cache_control: dict[str, Any] = {"type": "ephemeral"}
        if ttl:
            cache_control["ttl"] = ttl
        blocks[-1]["cache_control"] = cache_control
    return blocks


def parse_structured[T: BaseModel](
    output_format: type[T],
    *,
    user: str,
    system: str | list[dict[str, Any]] | None = None,
    model: str | None = None,
    thinking: bool = False,
    max_tokens: int = 16000,
) -> tuple[T, Any]:
    """One-shot structured extraction. Returns (parsed model, usage)."""
    kwargs: dict[str, Any] = {}
    if system is not None:
        kwargs["system"] = system
    if thinking:
        kwargs["thinking"] = {"type": "adaptive"}
    response = get_client().messages.parse(
        model=model or settings().model_primary,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": user}],
        output_format=output_format,
        **kwargs,
    )
    return response.parsed_output, response.usage


def stream_text(
    *,
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]] | None = None,
    model: str | None = None,
    thinking: bool = True,
    max_tokens: int = 64000,
) -> Iterator[str]:
    """Stream narration text chunks. Caller is responsible for assembling history."""
    kwargs: dict[str, Any] = {}
    if system is not None:
        kwargs["system"] = system
    if thinking:
        kwargs["thinking"] = {"type": "adaptive"}
    with get_client().messages.stream(
        model=model or settings().model_primary,
        max_tokens=max_tokens,
        messages=messages,
        **kwargs,
    ) as stream:
        yield from stream.text_stream


def structured_batch_request(
    custom_id: str,
    output_format: type[BaseModel],
    *,
    user: str,
    system: str | list[dict[str, Any]] | None = None,
    model: str | None = None,
    thinking: bool = True,
    max_tokens: int = 16000,
) -> Request:
    """Build a Batches API request with a JSON-schema-constrained output."""
    params: dict[str, Any] = {
        "model": model or settings().model_primary,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": output_format.model_json_schema(),
            }
        },
    }
    if system is not None:
        params["system"] = system
    if thinking:
        params["thinking"] = {"type": "adaptive"}
    return Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(**params))


def run_batch(
    requests: Iterable[Request],
    *,
    poll_seconds: int = 30,
    on_status: Any = None,
) -> dict[str, Any]:
    """Submit a batch, poll to completion, and return {custom_id: Message | error string}."""
    client = get_client()
    batch = client.messages.batches.create(requests=list(requests))
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        if batch.processing_status == "ended":
            break
        if on_status:
            on_status(batch)
        time.sleep(poll_seconds)

    results: dict[str, Any] = {}
    for result in client.messages.batches.results(batch.id):
        if result.result.type == "succeeded":
            results[result.custom_id] = result.result.message
        else:
            results[result.custom_id] = f"error:{result.result.type}"
    return results


def parse_batch_message[T: BaseModel](message: Any, output_format: type[T]) -> T:
    """Validate a batch result message's JSON text against a Pydantic schema."""
    text = next(b.text for b in message.content if b.type == "text")
    return output_format.model_validate(json.loads(text))
