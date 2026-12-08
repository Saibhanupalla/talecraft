"""Intent classification: deterministic rules for control phrases, the fast model for the rest.

Control phrases ("say that again", "undo", "help", "hint", "continue") must never depend on
a 3B model's mood: they are matched by whole-utterance patterns and cost no LLM call.
Anything else, including "go back to the inn" (a move, not an undo), goes to the model.
"""

from __future__ import annotations

import re
from typing import Any

from talecraft.engine.prompts import INTENT_SYSTEM
from talecraft.engine.state import Intent

_FILLER = r"(?:please|now|okay|ok|um|uh|hey|narrator|sorry|so|just|could you|can you|would you)"

_RULES: list[tuple[str, list[str]]] = [
    (
        "meta_repeat",
        [
            r"(?:say|read|tell me) (?:that|it|this) (?:again|once more)",
            r"(?:repeat|replay)(?: that| it| the last (?:line|bit|part))?(?: again)?",
            r"(?:come again|pardon|pardon me|what was that|i didn ?t (?:catch|hear) that)",
            r"what did (?:he|she|they|you|it) (?:just )?say",
            r"one more time",
        ],
    ),
    (
        "meta_back",
        [
            r"(?:undo|rewind)(?: that| it| the last (?:turn|move))?",
            r"go back(?: a (?:step|turn))?(?:,? i didn ?t mean (?:that|it))?",
            r"take (?:that|it) back",
            r"i didn ?t mean (?:that|it)",
        ],
    ),
    (
        "meta_help",
        [
            r"help(?: me)?",
            r"how do (?:i|you) play(?: this(?: game)?)?",
            r"how does (?:this|the game) work",
            r"what are the (?:controls|commands|rules)",
            r"what (?:can|do) i (?:say|type)",
            r"instructions",
        ],
    ),
    (
        "meta_hint",
        [
            r"(?:give me )?(?:a )?(?:hint|clue|tip)",
            r"i ?m stuck",
            r"i don ?t know what to do",
            r"what (?:should|do|must) i do(?: now| next)?",
            r"where (?:should|do) i go(?: now| next)?",
            r"what now",
        ],
    ),
    (
        "continue",
        [
            r"(?:continue|go on|carry on|keep going|next|move on|proceed)(?: please)?",
            r"what happens next",
            r"(?:skip ahead|next chapter|next scene)",
            r"(?:start|begin)(?: the| a)?(?: story| game| adventure)?",
            r"let'?s (?:start|begin|go)",
        ],
    ),
]

_COMPILED = [
    (kind, re.compile(rf"^(?:{_FILLER} )*(?:{'|'.join(patterns)})(?: {_FILLER})*$"))
    for kind, patterns in _RULES
]


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("'", " ")
    text = re.sub(r"[^a-z0-9 ,]+", " ", text)
    text = re.sub(r"\s*,\s*", ", ", text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def quick_intent(text: str) -> Intent | None:
    """Rule match for control phrases, or None when the model should decide."""
    norm = normalize(text)
    if not norm:
        return None
    for kind, pattern in _COMPILED:
        if pattern.match(norm) or pattern.match(norm.replace(",", "")):
            return Intent(type=kind)
    return None


def intent_prompt(player_input: str, *, present: list[str], location: str) -> str:
    return (
        f"Characters currently in the story: {', '.join(present) or 'unknown'}\n"
        f"Player location: {location}\n"
        f"Player input: {player_input}"
    )


def classify_intent(
    player_input: str, *, present: list[str], location: str, model: str
) -> tuple[Intent, Any]:
    """Returns (intent, usage); usage is None when a rule matched."""
    rule = quick_intent(player_input)
    if rule is not None:
        return rule, None
    from talecraft.llm.client import parse_structured

    return parse_structured(
        Intent,
        system=INTENT_SYSTEM,
        user=intent_prompt(player_input, present=present, location=location),
        model=model,
        max_tokens=256,
    )
