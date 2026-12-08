"""Full engine turns with a fake LLM: undo, streaming, rollback, hints, intents, spoilers."""

import pytest

from talecraft.engine.graph import run_turn
from talecraft.engine.intents import quick_intent
from talecraft.engine.prompts import OPENING_INPUT, world_digest
from talecraft.engine.state import UNDO_DEPTH, GameState, Intent
from talecraft.engine.streaming import complete_array_items, complete_string_field
from talecraft.world.loader import load_world

from .fakes import FakeLLM, gm, install_fake_llm


@pytest.fixture
def llm(monkeypatch) -> FakeLLM:
    return install_fake_llm(monkeypatch)


def test_go_back_restores_full_state(llm):
    game = GameState.new("treasure-island")
    run_turn(game, OPENING_INPUT)
    before = game.model_copy(deep=True)

    llm.gm_queue.append(
        gm(
            ("narrator", "You pocket the spyglass and step out into the lane."),
            location="the lane outside the inn",
            inventory_add=["spyglass"],
            npc_attitude_updates={"Billy Bones": "suspicious"},
            divergence_note="Jim took the captain's spyglass.",
            advance_story=True,
        )
    )
    llm.intents["take the spyglass and go outside"] = Intent(type="take", target="spyglass")
    run_turn(game, "take the spyglass and go outside")
    assert game.location == "the lane outside the inn"
    assert game.inventory == ["spyglass"]
    assert game.timeline_index == before.timeline_index + 1

    result = run_turn(game, "go back")
    assert result["intent"].type == "meta_back"
    assert "take the spyglass" in result["output_text"]
    for field in (
        "location",
        "inventory",
        "timeline_index",
        "chapter",
        "npc_attitudes",
        "divergences",
        "recent_turns",
        "turn_count",
        "stalled_turns",
    ):
        assert getattr(game, field) == getattr(before, field), field
    assert run_turn(game, "undo")["output_text"].startswith("We go back")
    assert run_turn(game, "undo")["output_text"] == "There is nothing to go back to."


def test_undo_depth_is_bounded(llm):
    game = GameState.new("treasure-island")
    for _ in range(UNDO_DEPTH + 3):
        run_turn(game, "look around")
    assert len(game.undo_stack) == UNDO_DEPTH


def test_lines_stream_before_the_turn_finishes(llm):
    llm.chunk = 5
    game = GameState.new("treasure-island")
    heard: list[tuple[str, str]] = []
    result = run_turn(game, OPENING_INPUT, on_line=lambda s, t: heard.append((s, t)))
    assert heard == [(line["speaker"], line["text"]) for line in result["lines"]]
    assert heard[1][0] == "Billy Bones"
    assert result["choices"] == ["Fetch the rum", "Ask about the chest", "Look outside"]


def test_first_line_is_emitted_while_json_is_still_arriving(llm, monkeypatch):
    from talecraft.engine import graph

    llm.chunk = 3
    received = {"now": 0}
    first_line_at: list[int] = []

    def tracking(output_format, *, on_text, **kw):
        def spy(buffer: str) -> None:
            received["now"] = len(buffer)
            on_text(buffer)

        return llm.stream_structured(output_format, on_text=spy, **kw)

    monkeypatch.setattr(graph, "stream_structured", tracking)
    game = GameState.new("treasure-island")
    run_turn(game, OPENING_INPUT, on_line=lambda s, t: first_line_at.append(received["now"]))
    assert first_line_at and first_line_at[0] < received["now"] / 2


def test_cast_reply_streams(llm):
    game = GameState.new("treasure-island")
    llm.intents["ask the captain about his chest"] = Intent(
        type="talk", target="the captain", utterance="what's in your chest?"
    )
    heard = []
    run_turn(game, "ask the captain about his chest", on_line=lambda s, t: heard.append(s))
    assert heard == ["Billy Bones"]
    assert "Billy Bones" in game.met


def test_failed_turn_rolls_back_state(llm):
    game = GameState.new("treasure-island")
    run_turn(game, OPENING_INPUT)
    before = game.model_dump()
    llm.fail = RuntimeError("provider down")
    with pytest.raises(RuntimeError):
        run_turn(game, "look around")
    assert game.model_dump() == before


def test_hints_escalate_then_reset_on_new_beat(llm):
    bible = load_world("treasure-island")
    game = GameState.new("treasure-island")
    first = run_turn(game, "give me a hint")["output_text"]
    assert first.startswith(bible.hint_for(0).nudge)
    assert run_turn(game, "hint")["output_text"] == bible.hint_for(0).explicit
    assert run_turn(game, "I'm stuck")["output_text"] == bible.hint_for(0).explicit
    llm.gm_queue.append(gm(("narrator", "The old sailor arrives."), advance_story=True))
    run_turn(game, "look around")
    assert run_turn(game, "hint")["output_text"].startswith(bible.hint_for(1).nudge)
    assert game.undo_stack and len(game.recent_turns) == 1  # hints are not story turns


def test_every_beat_has_a_plain_language_hint():
    bible = load_world("treasure-island")
    assert {h.timeline_index for h in bible.hints} == {e.timeline_index for e in bible.timeline}
    for hint in bible.hints:
        assert hint.nudge and hint.explicit
        assert "timeline" not in hint.explicit.lower()


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("say that again", "meta_repeat"),
        ("Pardon?", "meta_repeat"),
        ("what did he just say?", "meta_repeat"),
        ("go back, I didn't mean that", "meta_back"),
        ("undo", "meta_back"),
        ("How do I play this game?", "meta_help"),
        ("help", "meta_help"),
        ("I'm stuck", "meta_hint"),
        ("what should I do now?", "meta_hint"),
        ("continue", "continue"),
        ("start the story", "continue"),
        ("what happens next?", "continue"),
    ],
)
def test_control_phrases_never_need_the_model(text, kind):
    assert quick_intent(text).type == kind


@pytest.mark.parametrize(
    "text",
    [
        "go back to the inn",
        "hide behind the barrels",
        "ask Silver for help",
        "next to me?",
        "start a fire",
    ],
)
def test_story_actions_go_to_the_model(text):
    assert quick_intent(text) is None


def test_gm_digest_has_no_future_chapters_or_characters():
    bible = load_world("treasure-island")
    digest = world_digest(bible, chapter=3)
    later = [c for c in bible.chapters if c.number > 3]
    assert all(c.summary not in digest for c in later)
    assert all(f"ch{c.number} " not in digest for c in later)
    for name in ("Long John Silver", "Ben Gunn", "Israel Hands", "Captain Smollett"):
        assert name not in digest
    assert bible.meta.premise in digest
    assert "Billy Bones" in world_digest(bible, chapter=1)


def test_stream_extractors_handle_partial_json():
    buf = '{"lines": [{"speaker": "narrator", "text": "A \\"quoted\\" } brace"}, {"speaker": "Pe'
    items = complete_array_items(buf, "lines")
    assert len(items) == 1 and '\\"quoted\\" }' in items[0]
    assert complete_string_field('{"reply": "Aye, lad', "reply") is None
    assert complete_string_field('{"reply": "Aye, \\"lad\\"", "x', "reply") == 'Aye, "lad"'


def test_choices_are_short_player_voiced_actions():
    from talecraft.engine.graph import _clean_choices

    raw = [
        "This is Billy Bones gruffly demanding an explanation for anything",
        "You could try easing his nerves by offering another rum.",
        "ask about the map",
        "Ask about the map",
        "Walk over to the window and look very carefully at every ship in the harbour below",
    ]
    assert _clean_choices(raw) == ["Ask about the map"]
