"""Unit tests for the compiler and LLM helpers (no API calls)."""

from pathlib import Path

import pytest

from talecraft.compiler.gutenberg import (
    BOOKS,
    GUTENBERG_DIR,
    load_chapters,
    segment_chapters,
    strip_boilerplate,
)
from talecraft.llm.client import stable_system
from talecraft.world.schema import ChapterExtraction, WorldBible

CACHED_TEXT = GUTENBERG_DIR / "treasure-island.txt"


@pytest.mark.skipif(not CACHED_TEXT.exists(), reason="gutenberg text not fetched")
def test_segmentation_full_book():
    body = strip_boilerplate(CACHED_TEXT.read_text(encoding="utf-8"))
    chapters = segment_chapters(body)
    _, expected = BOOKS["treasure-island"]
    assert len(chapters) == expected
    assert chapters[0].title == "The Old Sea-dog at the Admiral Benbow"
    assert chapters[0].part.startswith("PART ONE")
    assert chapters[-1].title == "And Last"
    assert chapters[-1].part.startswith("PART SIX")
    # Chapter numbers are positional and contiguous.
    assert [c.number for c in chapters] == list(range(1, expected + 1))
    # No chapter should be suspiciously small or huge (merge/split bug guard).
    for c in chapters:
        assert 3000 < len(c.text) < 30000, f"chapter {c.number} length {len(c.text)}"


@pytest.mark.skipif(not CACHED_TEXT.exists(), reason="gutenberg text not fetched")
def test_chapters_json_round_trip(tmp_path: Path):
    chapters = load_chapters("treasure-island")
    assert chapters[6].title == "I Go to Bristol"  # ch7, known misprint region is intact


def test_fetch_text_falls_back_to_mirror(tmp_path: Path, monkeypatch):
    import httpx

    from talecraft.compiler import gutenberg

    requested: list[str] = []

    def fake_get(url, **_):
        requested.append(url)
        status = 503 if url.startswith(gutenberg.GUTENBERG_MIRRORS[0]) else 200
        return httpx.Response(status, text="book text", request=httpx.Request("GET", url))

    monkeypatch.setattr(gutenberg, "GUTENBERG_DIR", tmp_path)
    monkeypatch.setattr(gutenberg.httpx, "get", fake_get)

    assert gutenberg.fetch_text("treasure-island") == "book text"
    assert requested == [f"{m}/cache/epub/120/pg120.txt" for m in gutenberg.GUTENBERG_MIRRORS]
    assert (tmp_path / "treasure-island.txt").read_text(encoding="utf-8") == "book text"


def test_stable_system_is_deterministic():
    # Byte-stable joins are what keep Ollama's prompt-prefix KV cache warm.
    a = stable_system("frozen system prompt", "big world bible")
    b = stable_system("frozen system prompt", "big world bible")
    assert a == b
    assert a == "frozen system prompt\n\nbig world bible"


def test_world_bible_alias_lookup():
    bible = WorldBible(
        book="b",
        title="t",
        chapters=[],
        characters=[
            {
                "canonical_name": "Long John Silver",
                "aliases": ["Barbecue", "the sea-cook"],
            }
        ],
        locations=[],
        timeline=[],
    )
    assert bible.character_by_name("barbecue").canonical_name == "Long John Silver"
    assert bible.character_by_name("Long John Silver") is not None
    assert bible.character_by_name("Israel Hands") is None


def test_chapter_extraction_schema_is_strict():
    schema = ChapterExtraction.model_json_schema()
    assert schema["additionalProperties"] is False
