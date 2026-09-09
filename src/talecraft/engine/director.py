"""Story director: keeps the plot moving for players who haven't read the book.

The world bible carries an ordered event timeline. ``GameState.timeline_index``
points at the next beat that has not yet happened. The director turns that into
per-turn guidance for the Game Master:

- ``steer``    normal play: name the next beat, advance when it happens.
- ``nudge``    the player has stalled: bring the beat to them this turn.
- ``continue`` the player asked to move on: perform the beat now and resolve it.

All output here goes in the *volatile* user message (after the prompt-cache
breakpoint), never in the frozen system prompt.
"""

from __future__ import annotations

from typing import Literal

from talecraft.engine.state import GameState
from talecraft.world.schema import TimelineEvent, WorldBible

#: Turns without ``advance_story`` before the world starts acting on its own.
STALL_TURNS = 2

Mode = Literal["steer", "nudge", "continue"]


def current_beat(bible: WorldBible, game: GameState) -> TimelineEvent | None:
    """The next canonical event that has not happened yet, or None at story end."""
    if 0 <= game.timeline_index < len(bible.timeline):
        return bible.timeline[game.timeline_index]
    return None


def chapter_progress(bible: WorldBible, game: GameState) -> tuple[int, int]:
    """(beats completed, beats total) for the player's current chapter."""
    in_chapter = [ev for ev in bible.timeline if ev.chapter == game.chapter]
    done = sum(1 for ev in in_chapter if ev.timeline_index < game.timeline_index)
    return done, len(in_chapter)


def pick_mode(game: GameState, *, requested_continue: bool) -> Mode:
    if requested_continue:
        return "continue"
    if game.stalled_turns >= STALL_TURNS:
        return "nudge"
    return "steer"


def director_brief(bible: WorldBible, game: GameState, mode: Mode) -> str:
    """Guidance block appended to the GM user message."""
    beat = current_beat(bible, game)
    if beat is None:
        return (
            "<story_direction>\n"
            "The canonical story has reached its end. Improvise a satisfying continuation "
            "consistent with everything that happened; advance_story=false.\n"
            "</story_direction>"
        )
    who = ", ".join(beat.participants) or "unspecified"
    done, total = chapter_progress(bible, game)
    head = (
        f"Next canonical beat (chapter {beat.chapter}, beat {done + 1} of {total}): "
        f"{beat.summary}\nPeople involved: {who}."
    )
    if mode == "continue":
        body = (
            "The player asked to move the story on. Perform this beat NOW as the scene: "
            "make it happen on stage with the people involved, let the player witness or "
            "take part, and resolve it. Set advance_story=true. Do not stall or ask "
            "permission."
        )
    elif mode == "nudge":
        body = (
            f"The player has stalled for {game.stalled_turns} turns and does not know "
            "the story. The world must act: bring this beat to them this turn — someone "
            "arrives, something happens, time passes. Make it vivid and give them a "
            "clear thing to do. If the beat completes, set advance_story=true."
        )
    else:
        body = (
            "Steer gently toward this beat. If the player's action plausibly triggers it, "
            "play it out and set advance_story=true. If the player asks the narrator what "
            "to do next, answer in-world with a concrete nudge toward it (never mention "
            "chapters or the book). Never reveal beats beyond this one."
        )
    return f"<story_direction>\n{head}\n{body}\n</story_direction>"
