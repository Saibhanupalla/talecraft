"""Engine unit tests that require no API access."""

from talecraft.engine.graph import meta_node, parse_intent_node, route_intent
from talecraft.engine.prompts import OPENING_INPUT
from talecraft.engine.state import GameState, Intent, Turn


def _turn(intent_type: str, **kwargs) -> dict:
    return {
        "game": kwargs.get("game", GameState()),
        "player_input": kwargs.get("player_input", "hello"),
        "intent": Intent(type=intent_type, target=kwargs.get("target", "")),
    }


def test_route_talk_goes_to_cast():
    assert route_intent(_turn("talk", target="Long John Silver")) == "cast"


def test_route_meta_goes_to_meta():
    for t in ("meta_back", "meta_repeat", "meta_help"):
        assert route_intent(_turn(t)) == "meta"


def test_route_default_goes_to_game_master():
    for t in ("move", "examine", "take", "use", "attack", "wait", "ask_narrator", "other"):
        assert route_intent(_turn(t)) == "game_master"


def test_opening_input_bypasses_classifier_and_reaches_gm():
    # No LLM call should happen: the sentinel opening prompt is routed
    # straight to the game master, never to meta/help.
    out = parse_intent_node({"game": GameState(), "player_input": OPENING_INPUT})
    assert route_intent({"intent": out["intent"]}) == "game_master"


def test_meta_repeat_returns_last_response():
    game = GameState()
    game.recent_turns.append(Turn(player="look", response="You see the inn.", speaker="narrator"))
    out = meta_node(_turn("meta_repeat", game=game))
    assert out["output_text"] == "You see the inn."


def test_meta_back_restores_snapshot():
    game = GameState(turn_count=0, location="the inn")
    game.push_undo(game.snapshot())
    game.turn_count = 1
    game.location = "the cove"
    game.recent_turns.append(Turn(player="go to the cove", response="Waves.", speaker="narrator"))
    out = meta_node(_turn("meta_back", game=game))
    assert "go to the cove" in out["output_text"]
    assert game.recent_turns == []
    assert (game.turn_count, game.location, game.undo_stack) == (0, "the inn", [])


def test_state_brief_contains_position_and_inventory():
    game = GameState(chapter=3, inventory=["oilskin packet"])
    brief = game.state_brief()
    assert "chapter 3" in brief
    assert "oilskin packet" in brief
    assert brief.startswith("<game_state>")


def test_gamestate_round_trips_json():
    game = GameState(inventory=["map"], npc_attitudes={"Long John Silver": "wary"})
    restored = GameState.model_validate_json(game.model_dump_json())
    assert restored == game


def test_meta_repeat_replays_stored_lines():
    from talecraft.engine.state import SpokenLine

    game = GameState()
    game.recent_turns.append(
        Turn(
            player="look",
            response="You see the inn. Stay here, boy.",
            speaker="narrator",
            lines=[
                SpokenLine(speaker="narrator", text="You see the inn."),
                SpokenLine(speaker="Billy Bones", text="Stay here, boy."),
            ],
        )
    )
    out = meta_node(_turn("meta_repeat", game=game))
    assert [line["speaker"] for line in out["lines"]] == ["narrator", "Billy Bones"]
