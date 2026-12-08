"""Helpers for multi-speaker radio-play turns."""

from __future__ import annotations

from typing import Any

from talecraft.engine.state import GameState, GMResponse, SpokenLine
from talecraft.world.schema import WorldBible

NARRATOR_LABELS = {"narrator", "narrative", "narration", "you", "player"}


def normalize_speaker(raw: str, bible: WorldBible | None = None) -> str:
    """Map a model-emitted speaker label onto a stable identity.

    The protagonist is the player, so their lines are voiced by the narrator.
    """
    key = (raw or "").strip()
    if not key or key.lower() in NARRATOR_LABELS:
        return "narrator"
    if bible is None:
        return key
    protagonists = bible.protagonist_names()
    if key.lower() in protagonists:
        return "narrator"
    entry = bible.character_by_name(key)
    if entry is None:
        return key
    if entry.canonical_name.lower() in protagonists:
        return "narrator"
    return entry.canonical_name


def lines_from_gm(gm: GMResponse, bible: WorldBible) -> list[SpokenLine]:
    lines: list[SpokenLine] = []
    for line in gm.lines:
        text = line.text.strip()
        if not text:
            continue
        lines.append(SpokenLine(speaker=normalize_speaker(line.speaker, bible), text=text))
    if lines:
        return lines
    narration = gm.narration.strip()
    if narration:
        return [SpokenLine(speaker="narrator", text=narration)]
    return []


def lines_from_cast(speaker: str, reply: str, bible: WorldBible) -> list[SpokenLine]:
    text = reply.strip()
    if not text:
        return []
    return [SpokenLine(speaker=normalize_speaker(speaker, bible), text=text)]


def join_lines(lines: list[SpokenLine] | list[dict[str, str]]) -> str:
    parts: list[str] = []
    for line in lines:
        text = line.text if isinstance(line, SpokenLine) else str(line.get("text", ""))
        if text.strip():
            parts.append(text.strip())
    return " ".join(parts)


def as_dicts(lines: list[SpokenLine]) -> list[dict[str, str]]:
    return [{"speaker": line.speaker, "text": line.text} for line in lines]


def situation_payload(game: GameState) -> dict[str, Any]:
    from talecraft.engine.director import chapter_progress, current_beat
    from talecraft.world.loader import load_world

    bible = load_world(game.book)
    chapter = next((c for c in bible.chapters if c.number == game.chapter), None)
    beat = current_beat(bible, game)
    done, total = chapter_progress(bible, game)
    voiced = {sheet.character for sheet in bible.voice_sheets}
    protagonists = bible.protagonist_names()
    present: list[str] = []
    for character in bible.characters:
        if game.chapter not in character.chapters:
            continue
        if character.canonical_name.lower() in protagonists:
            continue
        if voiced and character.canonical_name not in voiced:
            continue
        present.append(character.canonical_name)
    return {
        "location": game.location,
        "chapter": game.chapter,
        "chapter_title": chapter.title if chapter else "",
        "part": chapter.part if chapter else "",
        "inventory": list(game.inventory),
        "present": present[:8],
        "beat": done,
        "beats_total": total,
        "next_beat": beat.summary if beat else "",
        "story_complete": beat is None,
    }
