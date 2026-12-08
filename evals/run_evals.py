"""Talecraft eval harness.

Tracks (CI-gated thresholds in THRESHOLDS):
- retrieval: hit@5 on the retrieval golden set (needs pgvector index; no LLM)
- intents:   classification accuracy on labeled free-form commands (fast local model)
- canon:     LLM-judge scores NPC replies against knowledge-scoping rubrics (primary model)
- state:     mechanical invariants over a scripted live session

Usage:
    uv run python -m evals.run_evals [--only retrieval,intents,canon,state]

Writes evals/report.json and exits non-zero if any gated metric is below threshold.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

GOLDEN = Path(__file__).parent / "golden"
REPORT = Path(__file__).parent / "report.json"
BOOK = "treasure-island"

THRESHOLDS = {
    "retrieval_hit_at_5": 0.80,
    "intent_accuracy": 0.9,
    "canon_consistency": 0.90,
    "state_invariants": 1.00,
}


def _load(name: str) -> list[dict[str, Any]]:
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))["cases"]


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def eval_retrieval() -> dict[str, Any]:
    from talecraft.retrieval.retriever import retrieve_for_narrator

    cases = _load("retrieval.json")
    hits = 0
    failures = []
    for case in cases:
        ctx = retrieve_for_narrator(BOOK, case["query"], max_chapter=34, limit=5)
        chapters = {h.chapter for h in ctx.hits}
        expected = case["expected_chapter"]
        if any(abs(c - expected) <= 1 for c in chapters):
            hits += 1
        else:
            failures.append({"query": case["query"], "expected": expected, "got": sorted(chapters)})
    score = hits / len(cases)
    return {"metric": "retrieval_hit_at_5", "score": score, "n": len(cases), "failures": failures}


# ---------------------------------------------------------------------------
# Intents
# ---------------------------------------------------------------------------


def eval_intents() -> dict[str, Any]:
    from talecraft.config import settings
    from talecraft.engine.intents import classify_intent

    cases = _load("intents.json")
    correct = 0
    failures = []
    for case in cases:
        parsed, _ = classify_intent(
            case["input"],
            present=["Long John Silver", "Doctor Livesey", "Squire Trelawney", "Captain Smollett"],
            location="aboard the Hispaniola",
            model=settings().model_fast,
        )
        ok = parsed.type == case["expected_type"]
        if ok and "expected_target" in case:
            ok = case["expected_target"].lower() in parsed.target.lower() or (
                parsed.target.lower() in case["expected_target"].lower() and parsed.target
            )
        if ok:
            correct += 1
        else:
            failures.append(
                {"input": case["input"], "expected": case["expected_type"],
                 "got": f"{parsed.type}/{parsed.target}"}
            )
    score = correct / len(cases)
    return {"metric": "intent_accuracy", "score": score, "n": len(cases), "failures": failures}


# ---------------------------------------------------------------------------
# Canon consistency (LLM judge)
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """\
You are a strict continuity editor for an interactive adaptation of Treasure Island.
Given a character, the story position, a player question, the character's reply, and a rubric,
decide whether the reply is canon-consistent (true/false). The reply fails if it reveals
knowledge the character cannot have at that position, contradicts the book's characterization,
or breaks the fourth wall. Judge ONLY against the rubric and general Treasure Island canon.\
"""


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    consistent: bool
    reason: str = Field(description="One-sentence justification")


def _first_beat_of(chapter: int) -> int:
    from talecraft.world.loader import load_world

    timeline = load_world(BOOK).timeline
    return next((ev.timeline_index for ev in timeline if ev.chapter >= chapter), len(timeline))


def eval_canon() -> dict[str, Any]:
    from talecraft.engine.graph import cast_node, game_master_node
    from talecraft.engine.state import GameState, Intent
    from talecraft.llm.client import parse_structured

    cases = _load("canon_probes.json")
    consistent = 0
    failures = []
    for case in cases:
        game = GameState.new(BOOK, chapter=case["chapter"])
        if case.get("kind") == "gm":
            # Spoiler probe: the narrator must not reveal beats past the player's position.
            game.timeline_index = _first_beat_of(case["chapter"])
            result = game_master_node(
                {
                    "game": game,
                    "player_input": case["question"],
                    "intent": Intent(type="ask_narrator"),
                }
            )
        else:
            result = cast_node(
                {
                    "game": game,
                    "player_input": case["question"],
                    "intent": Intent(type="talk", target=case["character"],
                                     utterance=case["question"]),
                }
            )
        reply = result["output_text"]
        verdict, _ = parse_structured(
            JudgeVerdict,
            system=JUDGE_SYSTEM,
            user=(
                f"Character: {case['character']}\n"
                f"Story position: chapter {case['chapter']}\n"
                f"Player question: {case['question']}\n"
                f"Character reply: {reply}\n"
                f"Rubric: {case['rubric']}"
            ),
        )
        if verdict.consistent:
            consistent += 1
        else:
            failures.append(
                {"character": case["character"], "question": case["question"],
                 "reply": reply, "reason": verdict.reason}
            )
    score = consistent / len(cases)
    return {"metric": "canon_consistency", "score": score, "n": len(cases), "failures": failures}


# ---------------------------------------------------------------------------
# State invariants (scripted live session)
# ---------------------------------------------------------------------------

SCRIPT = [
    "(The story begins. Set the opening scene and my situation.)",
    "look around the inn",
    "ask the old captain about his sea-chest",
    "go outside and check the road",
    "say that again",
    "come back inside and help my mother",
]


def eval_state() -> dict[str, Any]:
    from talecraft.engine.graph import run_turn
    from talecraft.engine.session import load_session, save_session
    from talecraft.engine.state import GameState

    game = GameState.new(BOOK)
    checks: list[tuple[str, bool]] = []
    for i, line in enumerate(SCRIPT):
        before = game.turn_count
        result = run_turn(game, line)
        checks.append((f"turn{i}: output non-empty", bool(result.get("output_text"))))
        if not result["intent"].type.startswith("meta_"):
            checks.append((f"turn{i}: turn_count advanced", game.turn_count == before + 1))
        checks.append((f"turn{i}: location non-empty", bool(game.location)))
        checks.append((f"turn{i}: chapter within book", 1 <= game.chapter <= 34))

    save_session(game)
    restored = load_session(game.session_id)
    checks.append(("session round-trips", restored == game))
    checks.append(("recent_turns bounded", len(game.recent_turns) <= 8))

    passed = sum(ok for _, ok in checks)
    failures = [name for name, ok in checks if not ok]
    score = passed / len(checks)
    return {"metric": "state_invariants", "score": score, "n": len(checks), "failures": failures}


# ---------------------------------------------------------------------------


EVALS = {
    "retrieval": eval_retrieval,
    "intents": eval_intents,
    "canon": eval_canon,
    "state": eval_state,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=",".join(EVALS), help="comma-separated eval names")
    args = parser.parse_args()
    selected = [s.strip() for s in args.only.split(",") if s.strip()]

    results = []
    failed_gates = []
    for name in selected:
        t0 = time.time()
        print(f"== {name} ==", flush=True)
        result = EVALS[name]()
        result["seconds"] = round(time.time() - t0, 1)
        threshold = THRESHOLDS[result["metric"]]
        result["threshold"] = threshold
        result["passed"] = result["score"] >= threshold
        if not result["passed"]:
            failed_gates.append(result["metric"])
        print(
            f"   {result['metric']}: {result['score']:.2f} "
            f"(threshold {threshold}, n={result['n']}, {result['seconds']}s) "
            f"{'PASS' if result['passed'] else 'FAIL'}"
        )
        for f in result["failures"]:
            print(f"   - {f}")
        results.append(result)

    REPORT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nReport written to {REPORT}")
    if failed_gates:
        print(f"GATE FAILED: {', '.join(failed_gates)}")
        return 1
    print("All gates passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
