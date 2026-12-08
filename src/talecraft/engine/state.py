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
    choices: list[str] = Field(default_factory=list)


#: Story turns that "go back" can undo. Each snapshot is a few KB of JSON.
UNDO_DEPTH = 5


def _default_book() -> str:
    from talecraft.config import settings

    return settings().default_book


class GameState(BaseModel):
    """Full session state. Persisted as JSONB per session."""

    session_id: str = Field(default_factory=lambda: str(uuid4()))
    book: str = Field(default_factory=_default_book)
    chapter: int = 1
    timeline_index: int = 0
    location: str = ""
    inventory: list[str] = Field(default_factory=list)
    npc_attitudes: dict[str, str] = Field(default_factory=dict)
    divergences: list[str] = Field(default_factory=list)
    rolling_summary: str = ""
    recent_turns: list[Turn] = Field(default_factory=list)
    turn_count: int = 0
    stalled_turns: int = 0  # consecutive turns with no story-beat progress
    hint_beat: int = -1  # timeline index the hint tier below refers to
    hint_level: int = 0  # 0 = next hint is the gentle nudge, 1 = the explicit step
    visited: list[str] = Field(default_factory=list)  # locations, in order of first visit
    met: list[str] = Field(default_factory=list)  # characters who have spoken to the player
    undo_stack: list[str] = Field(default_factory=list)  # snapshots before each story turn

    @classmethod
    def new(cls, book: str | None = None, **kwargs) -> "GameState":
        """A fresh game positioned at the book's opening."""
        from talecraft.world.loader import load_world

        game = cls(book=book or _default_book(), **kwargs)
        if not game.location:
            game.location = load_world(game.book).meta.opening_location or "the beginning"
        game.note_location()
        return game

    def note_location(self) -> None:
        if self.location and self.location not in self.visited:
            self.visited.append(self.location)

    def snapshot(self) -> str:
        return self.model_dump_json(exclude={"undo_stack"})

    def restore(self, snapshot: str) -> None:
        """Restore every field from a snapshot in place (callers hold this object)."""
        restored = type(self).model_validate_json(snapshot)
        for name in type(self).model_fields:
            if name != "undo_stack":
                setattr(self, name, getattr(restored, name))

    def push_undo(self, snapshot: str) -> None:
        self.undo_stack = [*self.undo_stack, snapshot][-UNDO_DEPTH:]

    def undo(self) -> bool:
        """Return to the state before the last story turn. False if nothing to undo."""
        if not self.undo_stack:
            return False
        *rest, last = self.undo_stack
        self.restore(last)
        self.undo_stack = rest
        return True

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
        "move", "talk", "examine", "take", "use", "attack", "hide", "wait",
        "ask_narrator", "continue", "meta_back", "meta_repeat", "meta_help", "meta_hint",
        "other",
    ]
    target: str = Field(default="", description="Object/place/character acted upon")
    utterance: str = Field(default="", description="For 'talk': what the player says")


class GMResponse(StrictModel):
    """Game Master structured turn output."""

    # Required: constrained decoders skip optional fields, and lines are the turn.
    lines: list[SpokenLine] = Field(
        min_length=1,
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
