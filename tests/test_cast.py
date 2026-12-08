"""Cast quality (CX-1): curated merge, voices for every speaker, strict validation."""

import pytest

from talecraft.compiler import pipeline
from talecraft.compiler.curation import CharacterOverride, Curation
from talecraft.compiler.gutenberg import Chapter
from talecraft.compiler.pipeline import blocking, merge, validate, world_dir
from talecraft.engine.speech import normalize_speaker
from talecraft.voice.tts import narrator_preset, preset_for
from talecraft.world.loader import load_world
from talecraft.world.schema import (
    ChapterCharacter,
    ChapterEvent,
    ChapterExtraction,
    TimelineEvent,
    WorldBible,
)

BOOK = "treasure-island"
OPENING_CHAPTERS = range(1, 7)


@pytest.fixture(scope="module")
def bible() -> WorldBible:
    return load_world(BOOK)


def test_committed_bible_has_no_cast_issues(bible):
    assert blocking(validate(bible)) == []
    report = (world_dir(BOOK) / "validation_report.txt").read_text(encoding="utf-8")
    assert "unresolved" not in report and "unvoiced" not in report


def test_every_opening_speaker_has_a_distinct_non_narrator_voice(bible):
    narrator = narrator_preset(bible)
    protagonists = bible.protagonist_names()
    speakers = {
        c.canonical_name
        for c in bible.characters
        if set(c.chapters) & set(OPENING_CHAPTERS) and c.canonical_name.lower() not in protagonists
    }
    assert {"Billy Bones", "Mrs. Hawkins", "Pew", "Black Dog", "Doctor Livesey"} <= speakers
    presets = {name: preset_for(bible, name) for name in speakers}
    for name, preset in presets.items():
        assert preset.voice != narrator.voice, f"{name} falls back to the narrator voice"
    voices = [(p.voice, p.speed) for p in presets.values()]
    assert len(set(voices)) == len(voices), "two opening characters share a voice"


def test_at_least_one_female_voice(bible):
    sheet = bible.voice_sheet("Mrs. Hawkins")
    assert sheet is not None and sheet.gender == "female"
    assert preset_for(bible, "Mrs. Hawkins").voice.startswith(("bf_", "af_"))


def test_speaker_labels_resolve_to_the_right_people(bible):
    assert normalize_speaker("Jim", bible) == "narrator"
    assert normalize_speaker("the captain", bible) == "Billy Bones"
    assert normalize_speaker("Blind Pew", bible) == "Pew"
    assert normalize_speaker("Captain Smollett", bible) == "Captain Smollett"
    assert normalize_speaker("Barbecue", bible) == "Long John Silver"
    names = [c.canonical_name for c in bible.characters]
    assert len(names) == len(set(names))
    assert not any("(" in n for n in names), "compiler annotations leaked into names"


def _bible(**kw) -> WorldBible:
    base = dict(book="b", title="t", chapters=[], characters=[], locations=[], timeline=[])
    return WorldBible(**{**base, **kw})


def test_validate_flags_unresolved_and_unvoiced_characters():
    bible = _bible(
        characters=[{"canonical_name": "Pew", "chapters": [1]}],
        timeline=[TimelineEvent(timeline_index=0, chapter=1, summary="x", participants=["crew"])],
    )
    problems = blocking(validate(bible))
    assert any(p.startswith("unresolved character 'crew'") for p in problems)
    assert any(p.startswith("unvoiced character 'Pew'") for p in problems)


def test_curated_merge_splits_one_name_across_chapters(monkeypatch):
    monkeypatch.setattr(pipeline, "resolve_aliases", lambda book, kind, names: {})

    def ext(*names: str, event: list[str]) -> ChapterExtraction:
        return ChapterExtraction(
            summary="s",
            characters=[ChapterCharacter(name=n, role="r") for n in names],
            locations=[],
            events=[ChapterEvent(summary="e", participants=event)],
        )

    chapters = [Chapter(number=n, title=f"c{n}", part="I", text="") for n in (1, 2)]
    extractions = {
        1: ext("captain", event=["captain", "crew"]),
        2: ext("captain", "Mother", event=["captain", "Mother"]),
    }
    curation = Curation(
        aliases={"captain": "Captain Smollett", "crew": None, "Mother": "Mrs. Hawkins"},
        chapter_aliases={1: {"captain": "Billy Bones"}},
        characters={"Mrs. Hawkins": CharacterOverride(role="Jim's mother", extra_chapters=[1])},
    )
    bible = merge("b", chapters, extractions, curation)
    by_name = {c.canonical_name: c for c in bible.characters}
    assert set(by_name) == {"Billy Bones", "Captain Smollett", "Mrs. Hawkins"}
    assert by_name["Mrs. Hawkins"].chapters == [1, 2]
    assert by_name["Mrs. Hawkins"].role == "Jim's mother"
    assert bible.timeline[0].participants == ["Billy Bones"]
    assert bible.timeline[1].participants == ["Captain Smollett", "Mrs. Hawkins"]
