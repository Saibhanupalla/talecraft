"""The game engine graph.

Flow per turn:
    parse_intent (fast model) ─┬─ talk ──────► cast (primary model, scoped retrieval)
                               ├─ meta_* ────► meta (no LLM)
                               └─ otherwise ─► game_master (primary, narrator retrieval)
    cast/game_master ────► chronicler (fast model, every N turns) ─► END

Prompt-cache architecture: GM and Cast system prompts are frozen strings plus a
deterministic world digest / persona sheet, kept byte-stable so Ollama's
prompt-prefix KV cache is reused every turn. All volatile state travels in the
user message.
"""

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from talecraft.config import settings
from talecraft.engine.director import director_brief, pick_mode
from talecraft.engine.prompts import (
    CAST_SYSTEM,
    CHRONICLER_SYSTEM,
    CONTINUE_INPUT,
    GM_SYSTEM,
    INTENT_SYSTEM,
    OPENING_HINT,
    OPENING_INPUT,
    persona_sheet,
    world_digest,
)
from talecraft.engine.speech import (
    as_dicts,
    join_lines,
    lines_from_cast,
    lines_from_gm,
    situation_payload,
)
from talecraft.engine.state import CastResponse, GameState, GMResponse, Intent, SpokenLine, Turn
from talecraft.llm.client import parse_structured, stable_system
from talecraft.obs import observe_stage
from talecraft.retrieval.retriever import retrieve_for_character, retrieve_for_narrator
from talecraft.world.loader import load_world

MAX_RECENT_TURNS = 8
CHRONICLE_EVERY = 6

HELP_TEXT = (
    "Speak your actions naturally: 'walk down to the bay', 'ask Silver about the map', "
    "'take the lantern'. Say 'say that again' to repeat, 'go back' to undo, "
    "or ask the narrator things like 'what do I see?'"
)


class EngineTurn(TypedDict, total=False):
    game: GameState
    player_input: str
    intent: Intent
    output_text: str
    speaker: str
    lines: list[dict[str, str]]
    choices: list[str]
    usage: dict[str, Any]
    trace: dict[str, Any]


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    return {
        "input_tokens": getattr(usage, "input_tokens", 0),
        "output_tokens": getattr(usage, "output_tokens", 0),
        "duration_ms": round(getattr(usage, "duration_ms", 0.0), 1),
        "model": getattr(usage, "model", ""),
        "provider": getattr(usage, "provider", ""),
    }


def _clean_choices(raw: list[str], limit: int = 3) -> list[str]:
    """Short, de-duplicated, player-voiced action chips."""
    out: list[str] = []
    for item in raw:
        text = " ".join(str(item).strip().strip('"').split())
        if not text or text.lower() in {c.lower() for c in out}:
            continue
        out.append(text[:60])
        if len(out) == limit:
            break
    return out


def _sync_chapter(state: GameState) -> None:
    """Keep chapter in lockstep with the timeline position."""
    bible = load_world(state.book)
    if not bible.timeline:
        return
    idx = min(state.timeline_index, len(bible.timeline) - 1)
    state.chapter = max(state.chapter, bible.timeline[idx].chapter)


def parse_intent_node(turn: EngineTurn) -> EngineTurn:
    if turn["player_input"] == OPENING_INPUT:
        # The synthetic opening prompt must reach the GM; small classifiers
        # tend to read it as a help request. Skip the LLM call entirely.
        return {"intent": Intent(type="other"), "usage": {}}
    if turn["player_input"] == CONTINUE_INPUT:
        return {"intent": Intent(type="continue"), "usage": {}}
    game = turn["game"]
    bible = load_world(game.book)
    present = [c.canonical_name for c in bible.characters if game.chapter in c.chapters]
    with observe_stage("intent") as span:
        intent, usage = parse_structured(
            Intent,
            system=INTENT_SYSTEM,
            user=(
                f"Characters currently in the story: {', '.join(present) or 'unknown'}\n"
                f"Player location: {game.location}\n"
                f"Player input: {turn['player_input']}"
            ),
            model=settings().model_fast,
            max_tokens=1024,
        )
        span.set_usage(usage)
    return {"intent": intent, "usage": {"intent": _usage_dict(usage)}}


def route_intent(turn: EngineTurn) -> str:
    kind = turn["intent"].type
    if kind == "talk":
        return "cast"
    if kind.startswith("meta_"):
        return "meta"
    return "game_master"


def game_master_node(turn: EngineTurn) -> EngineTurn:
    game = turn["game"]
    bible = load_world(game.book)
    with observe_stage("gm") as span:
        canon = retrieve_for_narrator(
            game.book,
            f"{game.location}: {turn['player_input']}",
            max_chapter=game.chapter,
            max_timeline_index=game.timeline_index,
        )
        system = stable_system(GM_SYSTEM, world_digest(bible))
        extra = f"\n\n{OPENING_HINT}" if turn["player_input"] == OPENING_INPUT else ""
        mode = pick_mode(game, requested_continue=turn["intent"].type == "continue")
        direction = director_brief(bible, game, mode)
        gm, usage = parse_structured(
            GMResponse,
            system=system,
            user=(
                f"{game.state_brief()}\n\n"
                f"<retrieved_canon>\n{canon.render()}\n</retrieved_canon>\n\n"
                f"{direction}\n\n"
                f"Player intent: {turn['intent'].type} (target: {turn['intent'].target or 'n/a'})\n"
                f"Player says/does: {turn['player_input']}"
                f"{extra}"
            ),
        )
        span.set_usage(usage)
    game.location = gm.location or game.location
    for item in gm.inventory_add:
        if item not in game.inventory:
            game.inventory.append(item)
    game.inventory = [i for i in game.inventory if i not in gm.inventory_remove]
    game.npc_attitudes.update(gm.npc_attitude_updates)
    if gm.divergence_note:
        game.divergences.append(gm.divergence_note)
    # "Continue" must always make progress, even if the model forgot the flag.
    if gm.advance_story or mode == "continue":
        game.timeline_index += 1
        game.stalled_turns = 0
        _sync_chapter(game)
    else:
        game.stalled_turns += 1
    script = lines_from_gm(gm, bible)
    spoken = as_dicts(script) or [{"speaker": "narrator", "text": gm.narration}]
    return {
        "output_text": join_lines(script) or gm.narration,
        "speaker": spoken[0]["speaker"] if spoken else "narrator",
        "lines": spoken,
        "choices": _clean_choices(gm.suggested_actions),
        "usage": {**turn.get("usage", {}), "gm": _usage_dict(usage)},
    }


def cast_node(turn: EngineTurn) -> EngineTurn:
    game = turn["game"]
    bible = load_world(game.book)
    intent = turn["intent"]
    entry = bible.character_by_name(intent.target)
    name = entry.canonical_name if entry else (intent.target or "a stranger")
    utterance = intent.utterance or turn["player_input"]

    with observe_stage("cast") as span:
        canon = retrieve_for_character(
            game.book,
            name,
            utterance,
            max_chapter=game.chapter,
            max_timeline_index=game.timeline_index,
        )
        system = stable_system(CAST_SYSTEM, persona_sheet(bible, name))
        cast, usage = parse_structured(
            CastResponse,
            system=system,
            user=(
                f"{game.state_brief()}\n\n"
                f"<retrieved_canon>\n{canon.render()}\n</retrieved_canon>\n\n"
                f"Your current attitude toward the player: "
                f"{game.npc_attitudes.get(name, 'neutral')}\n"
                f'The player says to you: "{utterance}"'
            ),
        )
        span.set_usage(usage)
    if cast.attitude_update:
        game.npc_attitudes[name] = cast.attitude_update
    game.stalled_turns += 1  # dialogue never advances the plot by itself
    script = lines_from_cast(name, cast.reply, bible)
    spoken = as_dicts(script) or [{"speaker": name, "text": cast.reply}]
    return {
        "output_text": join_lines(script) or cast.reply,
        "speaker": name,
        "lines": spoken,
        "choices": _clean_choices(cast.suggested_actions),
        "usage": {**turn.get("usage", {}), "cast": _usage_dict(usage)},
    }


def meta_node(turn: EngineTurn) -> EngineTurn:
    game = turn["game"]
    kind = turn["intent"].type
    if kind == "meta_repeat":
        if not game.recent_turns:
            text = "Nothing yet."
            return {
                "output_text": text,
                "speaker": "narrator",
                "lines": [{"speaker": "narrator", "text": text}],
            }
        last = game.recent_turns[-1]
        spoken = (
            [{"speaker": line.speaker, "text": line.text} for line in last.lines]
            if last.lines
            else [{"speaker": last.speaker, "text": last.response}]
        )
        return {"output_text": last.response, "speaker": last.speaker, "lines": spoken}
    if kind == "meta_back":
        if game.recent_turns:
            dropped = game.recent_turns.pop()
            game.turn_count = max(0, game.turn_count - 1)
            text = f"(rewound: {dropped.player!r})"
            return {
                "output_text": text,
                "speaker": "narrator",
                "lines": [{"speaker": "narrator", "text": text}],
            }
        text = "There is nothing to go back to."
        return {
            "output_text": text,
            "speaker": "narrator",
            "lines": [{"speaker": "narrator", "text": text}],
        }
    return {
        "output_text": HELP_TEXT,
        "speaker": "narrator",
        "lines": [{"speaker": "narrator", "text": HELP_TEXT}],
    }


def chronicler_node(turn: EngineTurn) -> EngineTurn:
    game = turn["game"]
    raw_lines = turn.get("lines") or [
        {"speaker": turn["speaker"], "text": turn["output_text"]}
    ]
    game.recent_turns.append(
        Turn(
            player=turn["player_input"],
            response=turn["output_text"],
            speaker=turn["speaker"],
            lines=[SpokenLine(speaker=line["speaker"], text=line["text"]) for line in raw_lines],
        )
    )
    game.turn_count += 1

    if len(game.recent_turns) <= MAX_RECENT_TURNS or game.turn_count % CHRONICLE_EVERY:
        game.recent_turns = game.recent_turns[-MAX_RECENT_TURNS:]
        return {}

    transcript = "\n".join(
        f"Player: {t.player}\n{t.speaker}: {t.response}" for t in game.recent_turns[:-4]
    )
    from pydantic import BaseModel

    class Summary(BaseModel):
        summary: str

    with observe_stage("chronicler") as span:
        parsed, usage = parse_structured(
            Summary,
            system=CHRONICLER_SYSTEM,
            user=(
                f"Existing summary:\n{game.rolling_summary or '(none)'}\n\n"
                f"New turns:\n{transcript}"
            ),
            model=settings().model_fast,
            max_tokens=2048,
        )
        span.set_usage(usage)
    game.rolling_summary = parsed.summary
    game.recent_turns = game.recent_turns[-4:]
    return {}


def build_engine():
    g = StateGraph(EngineTurn)
    g.add_node("parse_intent", parse_intent_node)
    g.add_node("game_master", game_master_node)
    g.add_node("cast", cast_node)
    g.add_node("meta", meta_node)
    g.add_node("chronicler", chronicler_node)

    g.set_entry_point("parse_intent")
    g.add_conditional_edges(
        "parse_intent",
        route_intent,
        {"cast": "cast", "meta": "meta", "game_master": "game_master"},
    )
    g.add_edge("game_master", "chronicler")
    g.add_edge("cast", "chronicler")
    g.add_edge("meta", END)
    g.add_edge("chronicler", END)
    return g.compile()


_ENGINE = None


def run_turn(game: GameState, player_input: str) -> EngineTurn:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = build_engine()
    from talecraft import obs

    trace = obs.start_turn(game.session_id, player_input)
    result = _ENGINE.invoke({"game": game, "player_input": player_input})
    obs.end_turn(
        trace,
        speaker=result.get("speaker", "narrator"),
        output_text=result.get("output_text", ""),
    )
    result["trace"] = trace.as_dict()
    result["situation"] = situation_payload(game)
    result.setdefault("choices", [])
    if not result.get("lines"):
        result["lines"] = [
            {
                "speaker": result.get("speaker", "narrator"),
                "text": result.get("output_text", ""),
            }
        ]
    return result
