"""World bible schemas.

Two layers:
1. Per-chapter extraction models — what the LLM produces for each chapter.
2. Merged canonical models — the compiled world bible after entity resolution.

All models forbid extra fields so the JSON schema sent to the API is strict.
"""

from pydantic import BaseModel, ConfigDict, Field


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


class WorldBible(StrictModel):
    book: str
    title: str
    chapters: list[ChapterMeta]
    characters: list[Character]
    locations: list[Location]
    timeline: list[TimelineEvent]
    voice_sheets: list[VoiceSheet] = Field(default_factory=list)

    def character_by_name(self, name: str) -> Character | None:
        low = name.lower()
        for c in self.characters:
            if c.canonical_name.lower() == low or low in (a.lower() for a in c.aliases):
                return c
        return None
