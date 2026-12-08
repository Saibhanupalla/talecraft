"""Hand-reviewed curation applied on top of the LLM extraction passes.

LLM entity resolution gets the long tail wrong (one "captain" is two people, groups such
as "crew" are not characters, minor characters get no voice). A small JSON file per book
fixes that deterministically, so the compiled bible is reproducible without re-running
any model:

- ``cast.json``  aliases (raw name -> canonical, null = not a character), per-chapter
  aliases, character overrides, voice-sheet renames, curated voice sheets and voices.
- ``book.json``  book metadata (title, protagonist, premise, narrator voice, ...).
- ``hints.json`` plain-language hints per timeline beat.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from talecraft.world.schema import BeatHint, BookMeta, Character, VoiceSheet

#: Sentinel returned for names that are explicitly not characters (groups, crowds).
NOT_A_CHARACTER = ""


class CharacterOverride(BaseModel):
    role: str | None = None
    aliases: list[str] = Field(default_factory=list)
    remove_aliases: list[str] = Field(default_factory=list)
    traits: list[str] | None = None
    speech_style: str | None = None
    extra_chapters: list[int] = Field(default_factory=list)


class VoiceChoice(BaseModel):
    voice: str
    speed: float = 1.0


class Curation(BaseModel):
    aliases: dict[str, str | None] = Field(default_factory=dict)
    chapter_aliases: dict[int, dict[str, str | None]] = Field(default_factory=dict)
    characters: dict[str, CharacterOverride] = Field(default_factory=dict)
    voice_sheet_renames: dict[str, str] = Field(default_factory=dict)
    voices: dict[str, VoiceChoice] = Field(default_factory=dict)
    voice_sheets: list[VoiceSheet] = Field(default_factory=list)
    event_summaries: dict[int, str] = Field(default_factory=dict)
    title: str = ""
    meta: BookMeta = Field(default_factory=BookMeta)
    hints: list[BeatHint] = Field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(self.aliases or self.characters or self.voice_sheets)

    def canonical(self, name: str, chapter: int, fallback: dict[str, str]) -> str:
        """Canonical character for a raw name in a chapter; NOT_A_CHARACTER drops it."""
        for table in (self.chapter_aliases.get(chapter, {}), self.aliases):
            if name in table:
                return table[name] or NOT_A_CHARACTER
        return fallback.get(name, name)

    def apply_character(self, entry: Character) -> None:
        override = self.characters.get(entry.canonical_name)
        if override is None:
            return
        if override.role is not None:
            entry.role = override.role
        if override.traits is not None:
            entry.traits = list(override.traits)
        if override.speech_style is not None:
            entry.speech_style = override.speech_style
        removed = {a.lower() for a in override.remove_aliases}
        entry.aliases = [a for a in entry.aliases if a.lower() not in removed]
        for alias in override.aliases:
            if alias != entry.canonical_name and alias not in entry.aliases:
                entry.aliases.append(alias)
        entry.chapters = sorted({*entry.chapters, *override.extra_chapters})
        if entry.chapters:
            entry.first_chapter = entry.chapters[0]

    def apply_voice_sheets(self, sheets: list[VoiceSheet], roster: set[str]) -> list[VoiceSheet]:
        """Rename LLM sheets, let curated sheets win, attach voices, drop non-roster sheets."""
        by_name: dict[str, VoiceSheet] = {}
        for sheet in sheets:
            name = self.voice_sheet_renames.get(sheet.character, sheet.character)
            by_name[name] = sheet.model_copy(update={"character": name})
        for sheet in self.voice_sheets:
            by_name[sheet.character] = sheet
        out: list[VoiceSheet] = []
        for name, sheet in by_name.items():
            if name not in roster:
                continue
            choice = self.voices.get(name)
            if choice is not None:
                sheet = sheet.model_copy(update={"voice": choice.voice, "speed": choice.speed})
            out.append(sheet)
        return out


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_curation(world_dir: Path) -> Curation:
    cast = _read(world_dir / "cast.json") or {}
    cast.pop("_comment", None)
    curation = Curation.model_validate(cast)
    book = _read(world_dir / "book.json") or {}
    curation.title = book.pop("title", "")
    curation.meta = BookMeta.model_validate(book)
    hints = _read(world_dir / "hints.json") or {}
    curation.hints = [BeatHint.model_validate(h) for h in hints.get("hints", [])]
    return curation
