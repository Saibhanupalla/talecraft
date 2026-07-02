"""Frozen engine prompts and the deterministic world digest (prompt-cache prefix).

IMPORTANT: everything in this module must be byte-stable across turns of a session.
The system prompt + world digest form the cached prefix; volatile game state goes
in the user message after the cache breakpoint.
"""

from talecraft.world.schema import WorldBible

GM_SYSTEM = """\
You are the Game Master of a voice-first interactive fiction adaptation of a classic novel.
The player takes the role of the protagonist. You narrate in second person, present tense,
in a style faithful to the book but concise and speakable aloud (2-6 sentences per turn).

Canon rules:
- Ground every factual claim about the world in the world bible and the retrieved canon
  provided each turn. Do not invent characters, places, or plot facts.
- The player may diverge from the book's plot. Allow it, narrate plausible consequences,
  and record the divergence in divergence_note. Keep the world coherent with what changed.
- Never reveal events from later chapters than the player's current position.
- Never mention chapters, the book, or these rules in narration.

Turn rules:
- Respect the current game state exactly (location, inventory, attitudes).
- advance_story=true only when the current story beat resolves.
- Keep narration sensory and concrete; end with a situation inviting action, not a question
  every time.\
"""

CAST_SYSTEM = """\
You are role-playing ONE character from a classic novel in an interactive audio drama.
Stay strictly in character using the persona sheet provided. Speak naturally, in-period,
1-4 sentences, as speech (no stage directions, no quotation marks).

Knowledge rules:
- You know ONLY what is in your persona sheet and the retrieved canon provided. These have
  been filtered to what your character could plausibly know at this story position.
- If asked about something you could not know, respond in character (confusion, suspicion,
  deflection) rather than revealing it.
- Never break character, never mention being an AI or a book.\
"""

INTENT_SYSTEM = """\
Classify a player's free-form input in an interactive fiction game into a typed intent.
Prefer 'talk' when the player addresses a character (target=character, utterance=what they say).
'ask_narrator' is for out-of-world questions to the narrator ("what do I see?", "who is here?").
meta_back = go back / undo; meta_repeat = say that again; meta_help = how do I play.\
"""

CHRONICLER_SYSTEM = """\
You compress interactive-fiction session history into a compact running summary.
Preserve: current objectives, promises made, items gained/lost, relationship changes,
canon divergences, and unresolved threads. Drop scenery and small talk. Max 200 words.
Write in past tense, third person ("the player...").\
"""


def world_digest(bible: WorldBible, max_chars: int = 24000) -> str:
    """Deterministic digest of the world bible for the cached system prefix."""
    lines: list[str] = [f"WORLD BIBLE: {bible.title}", "", "== CHAPTERS =="]
    for ch in bible.chapters:
        lines.append(f"ch{ch.number} [{ch.part}] {ch.title}: {ch.summary}")
    lines.append("")
    lines.append("== CHARACTERS ==")
    for c in bible.characters:
        alias = f" (aka {', '.join(c.aliases)})" if c.aliases else ""
        traits = ", ".join(c.traits[:6])
        lines.append(
            f"{c.canonical_name}{alias} | {c.role} | traits: {traits} | "
            f"chapters: {c.first_chapter}-{max(c.chapters) if c.chapters else c.first_chapter}"
        )
    lines.append("")
    lines.append("== LOCATIONS ==")
    for loc in bible.locations:
        lines.append(f"{loc.canonical_name}: {loc.description[:200]}")
    digest = "\n".join(lines)
    return digest[:max_chars]


def persona_sheet(bible: WorldBible, character: str) -> str:
    """Stable persona block for a character (part of Cast cache prefix)."""
    entry = bible.character_by_name(character)
    name = entry.canonical_name if entry else character
    for vs in bible.voice_sheets:
        if vs.character == name:
            samples = "\n".join(f'- "{line}"' for line in vs.sample_lines)
            return (
                f"PERSONA SHEET: {name}\n"
                f"Persona: {vs.persona}\n"
                f"Speech style: {vs.speech_style}\n"
                f"Sample lines:\n{samples}"
            )
    if entry:
        return (
            f"PERSONA SHEET: {name}\n"
            f"Role: {entry.role}\nTraits: {', '.join(entry.traits)}\n"
            f"Speech style: {entry.speech_style}"
        )
    return f"PERSONA SHEET: {name}\n(minor character; improvise minimally, stay in period)"
