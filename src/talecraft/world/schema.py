"""World bible schemas.

Two layers:
1. Per-chapter extraction models — what the LLM produces for each chapter.
2. Merged canonical models — the compiled world bible after entity resolution.

All models forbid extra fields so the JSON schema sent to the API is strict.
"""

import re

from pydantic import BaseModel, ConfigDict, Field

_HONORIFIC = re.compile(r"^(?:the |old |young |captain |cap'n |mr\.? |mrs\.? |dr\.? |master )+")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Layer 1: per-chapter extraction
# ---------------------------------------------------------------------------


class ChapterCharacter(StrictModel):
    name: str = Field(description="Name as used in this chapter")
    aliases: list[str] = Field(default_factory=list, description="Other names used here")
    role: str = Field(description="Role in this chapter, e.g. 'narrator', 'antagonist'")
    traits: list[str] = Field(default_factory=list, description="Traits evidenced here")
    speech_style: str = Field(default="", description="How they talk, with example phrasing")


class ChapterLocation(StrictModel):
    name: str
    description: str = Field(description="Sensory description grounded in the text")


class ChapterEvent(StrictModel):
    summary: str = Field(description="One-to-two sentence factual summary")
    participants: list[str] = Field(description="Character names involved")
    witnesses: list[str] = Field(
        default_factory=list,
        description="Characters who observed the event but did not act in it",
    )
    location: str = Field(default="", description="Where it happens, if identifiable")
    is_secret: bool = Field(
        default=False,
        description="True if only the participants/witnesses plausibly know this happened",
    )


class ChapterExtraction(StrictModel):
    """Everything extracted from a single chapter."""

    summary: str = Field(description="3-5 sentence chapter summary")
    characters: list[ChapterCharacter]
    locations: list[ChapterLocation]
    events: list[ChapterEvent] = Field(description="In narrative order")
    ambience: str = Field(
        default="", description="Dominant soundscape/mood, e.g. 'storm at sea, creaking timbers'"
    )


# ---------------------------------------------------------------------------
# Layer 2: merged canonical world bible
# ---------------------------------------------------------------------------


class AliasResolution(StrictModel):
    """LLM-assisted entity resolution output: canonical name -> all aliases."""

    class Group(StrictModel):
        canonical: str
        aliases: list[str]

    groups: list[Group]


class VoiceSheet(StrictModel):
    """Persona sheet used for both TTS voice selection and NPC dialogue prompting."""

    character: str
    persona: str = Field(description="2-3 sentence acting brief for this character")
    speech_style: str = Field(description="Diction, rhythm, catchphrases, dialect notes")
    sample_lines: list[str] = Field(description="2-3 representative lines from the book")
    tts_profile: str = Field(
        description=(
            "Voice casting note: age, register, pace, accent, "
            "e.g. 'gravelly, slow, West Country'"
        )
    )
    gender: str = Field(default="", description="'male', 'female' or '' if not applicable")
    voice: str = Field(
        default="",
        description="Curated TTS voice: a preset name or a blend like 'bm_fable:0.4,am_santa:0.6'",
    )
    speed: float = Field(default=1.0, description="Curated TTS speaking rate")


class Character(StrictModel):
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    role: str = ""
    traits: list[str] = Field(default_factory=list)
    speech_style: str = ""
    first_chapter: int = 0
    chapters: list[int] = Field(default_factory=list)


class Location(StrictModel):
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    first_chapter: int = 0
    chapters: list[int] = Field(default_factory=list)


class TimelineEvent(StrictModel):
    timeline_index: int
    chapter: int
    summary: str
    participants: list[str] = Field(default_factory=list, description="Canonical names")
    witnesses: list[str] = Field(default_factory=list, description="Canonical names")
    location: str = ""
    is_secret: bool = False


class ChapterMeta(StrictModel):
    number: int
    title: str
    part: str
    summary: str
    ambience: str = ""


class BookMeta(StrictModel):
    """Hand-written book metadata (data/world/<book>/book.json), so no book is hard-coded."""

    author: str = ""
    year: int = 0
    protagonist: str = ""
    protagonist_aliases: list[str] = Field(default_factory=list)
    pitch: str = ""
    premise: str = Field(default="", description="Non-spoiling outline of the book")
    opening_location: str = ""
    opening_hint: str = ""
    language: str = "en-gb"
    narrator_voice: str = "bm_george"
    source: str = ""


class BeatHint(StrictModel):
    """Plain-language hints for one timeline beat: a gentle nudge, then the explicit step."""

    timeline_index: int
    nudge: str
    explicit: str


class WorldBible(StrictModel):
    book: str
    title: str
    chapters: list[ChapterMeta]
    characters: list[Character]
    locations: list[Location]
    timeline: list[TimelineEvent]
    voice_sheets: list[VoiceSheet] = Field(default_factory=list)
    meta: BookMeta = Field(default_factory=BookMeta)
    hints: list[BeatHint] = Field(default_factory=list)

    def character_by_name(self, name: str) -> Character | None:
        low = name.lower().strip()
        for c in self.characters:
            if c.canonical_name.lower() == low:
                return c
        for c in self.characters:
            if low in (a.lower() for a in c.aliases):
                return c
        # "Captain Silver", "old Pew", "Mr. Hands": retry without the honorific.
        stripped = _HONORIFIC.sub("", low).strip()
        if stripped and stripped != low:
            return self.character_by_name(stripped)
        return None

    def protagonist_names(self) -> set[str]:
        names = {self.meta.protagonist, *self.meta.protagonist_aliases}
        return {n.lower() for n in names if n}

    def voice_sheet(self, character: str) -> VoiceSheet | None:
        return next((v for v in self.voice_sheets if v.character == character), None)

    def hint_for(self, timeline_index: int) -> BeatHint | None:
        return next((h for h in self.hints if h.timeline_index == timeline_index), None)
