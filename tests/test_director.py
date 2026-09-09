"""Story director — pure logic, no model access."""

from talecraft.engine.director import (
    STALL_TURNS,
    chapter_progress,
    current_beat,
    director_brief,
    pick_mode,
)
from talecraft.engine.graph import parse_intent_node, route_intent
from talecraft.engine.prompts import CONTINUE_INPUT
from talecraft.engine.state import GameState
from talecraft.world.schema import TimelineEvent, WorldBible


def _bible() -> WorldBible:
    return WorldBible(
        book="b",
        title="t",
        chapters=[],
        characters=[],
        locations=[],
        timeline=[
            TimelineEvent(timeline_index=0, chapter=1, summary="An old sailor arrives."),
            TimelineEvent(
                timeline_index=1, chapter=1, summary="He pays in gold.", participants=["Billy"]
            ),
            TimelineEvent(timeline_index=2, chapter=2, summary="Black Dog visits."),
        ],
    )


def test_current_beat_follows_timeline_index():
    bible = _bible()
    assert current_beat(bible, GameState(timeline_index=0)).summary == "An old sailor arrives."
    assert current_beat(bible, GameState(timeline_index=2)).summary == "Black Dog visits."
    assert current_beat(bible, GameState(timeline_index=3)) is None


def test_chapter_progress_counts_completed_beats():
    bible = _bible()
    assert chapter_progress(bible, GameState(chapter=1, timeline_index=0)) == (0, 2)
    assert chapter_progress(bible, GameState(chapter=1, timeline_index=1)) == (1, 2)
    assert chapter_progress(bible, GameState(chapter=2, timeline_index=2)) == (0, 1)


def test_pick_mode_escalates_on_stall_and_honours_continue():
    assert pick_mode(GameState(), requested_continue=False) == "steer"
    assert pick_mode(GameState(stalled_turns=STALL_TURNS), requested_continue=False) == "nudge"
    assert pick_mode(GameState(stalled_turns=0), requested_continue=True) == "continue"


def test_director_brief_names_beat_and_mode():
    bible = _bible()
    game = GameState(chapter=1, timeline_index=1)
    steer = director_brief(bible, game, "steer")
    assert "He pays in gold." in steer
    assert "beat 2 of 2" in steer
    assert "Billy" in steer
    assert "Steer gently" in steer
    assert "Perform this beat NOW" in director_brief(bible, game, "continue")
    assert "stalled" in director_brief(bible, GameState(stalled_turns=3), "nudge")


def test_director_brief_handles_story_end():
    brief = director_brief(_bible(), GameState(timeline_index=99), "steer")
    assert "reached its end" in brief


def test_continue_input_bypasses_classifier_and_reaches_gm():
    out = parse_intent_node({"game": GameState(), "player_input": CONTINUE_INPUT})
    assert out["intent"].type == "continue"
    assert route_intent({"intent": out["intent"]}) == "game_master"
