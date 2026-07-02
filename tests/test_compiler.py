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
from talecraft.llm.client import cached_system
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


def test_cached_system_breakpoint_on_last_block():
    blocks = cached_system("frozen system prompt", "big world bible")
    assert len(blocks) == 2
    assert "cache_control" not in blocks[0]
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}
    with_ttl = cached_system("only block", ttl="1h")
    assert with_ttl[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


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
