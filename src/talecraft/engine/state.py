"""Game state and engine I/O schemas."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SpokenLine(StrictModel):
    """One performed beat in a radio-play turn."""

    speaker: str = Field(
        description="'narrator' or a canonical character name from the world bible"
    )
    text: str = Field(description="One to three sentences spoken or narrated by this speaker")


class Turn(StrictModel):
    player: str
    response: str
    speaker: str = "narrator"
    lines: list[SpokenLine] = Field(default_factory=list)


class GameState(BaseModel):
    """Full session state. Persisted as JSONB per session."""

    session_id: str = Field(default_factory=lambda: str(uuid4()))
    book: str = "treasure-island"
    chapter: int = 1
    timeline_index: int = 0
    location: str = "the Admiral Benbow inn"
    inventory: list[str] = Field(default_factory=list)
    npc_attitudes: dict[str, str] = Field(default_factory=dict)
    divergences: list[str] = Field(default_factory=list)
    rolling_summary: str = ""
    recent_turns: list[Turn] = Field(default_factory=list)
    turn_count: int = 0
    stalled_turns: int = 0  # consecutive turns with no story-beat progress

    def state_brief(self) -> str:
        """Volatile state block placed AFTER the cache breakpoint."""
        recent = "\n".join(
            f"Player: {t.player}\n{t.speaker.title()}: {t.response}" for t in self.recent_turns
        )
        return (
            f"<game_state>\n"
            f"Position: chapter {self.chapter}, timeline index {self.timeline_index}\n"
            f"Location: {self.location}\n"
            f"Inventory: {', '.join(self.inventory) or 'empty'}\n"
            f"NPC attitudes: {self.npc_attitudes or 'neutral'}\n"
            f"Canon divergences so far: {'; '.join(self.divergences) or 'none'}\n"
            f"Story so far: {self.rolling_summary or '(session start)'}\n"
            f"Recent turns:\n{recent or '(none)'}\n"
            f"</game_state>"
        )


class Intent(StrictModel):
    """Typed player intent parsed from free-form input (fast-model path)."""

    type: Literal[
        "move", "talk", "examine", "take", "use", "attack", "wait",
        "ask_narrator", "continue", "meta_back", "meta_repeat", "meta_help", "other",
    ]
    target: str = Field(default="", description="Object/place/character acted upon")
    utterance: str = Field(default="", description="For 'talk': what the player says")


class GMResponse(StrictModel):
    """Game Master structured turn output."""

    lines: list[SpokenLine] = Field(
        default_factory=list,
        description=(
            "Radio-play script in performance order. Alternate narrator scene-setting "
            "with character speech. speaker is 'narrator' or a canonical character name."
        ),
    )
    narration: str = Field(
        default="",
        description="Optional plain recap of the turn. Prefer lines; used only if lines is empty.",
    )
    location: str = Field(description="Player location after this turn")
    inventory_add: list[str] = Field(default_factory=list)
    inventory_remove: list[str] = Field(default_factory=list)
    npc_attitude_updates: dict[str, str] = Field(
        default_factory=dict, description="Canonical character name -> new attitude"
    )
    advance_story: bool = Field(
        default=False, description="True if this turn completes the current story beat"
    )
    divergence_note: str = Field(
        default="", description="If the player bent canon, one sentence recording how"
    )
    suggested_actions: list[str] = Field(
        default_factory=list,
        description=(
            "2-3 short things the player might do next, phrased as the player would say "
            "them (max 6 words each). At least one leads toward the next story beat."
        ),
    )


class CastResponse(StrictModel):
    """NPC dialogue structured output."""

    reply: str = Field(description="The character's spoken reply, in their voice")
    attitude_update: str = Field(
        default="", description="New attitude toward the player, if it changed"
    )
    suggested_actions: list[str] = Field(
        default_factory=list,
        description=(
            "2-3 short things the player might say or do next in this conversation, "
            "phrased as the player would say them (max 6 words each)."
        ),
    )
