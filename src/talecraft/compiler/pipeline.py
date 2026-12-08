"""World bible compilation pipeline.

Passes:
1. Per-chapter extraction (local model, schema-constrained structured outputs).
2. LLM-assisted alias resolution for characters and locations.
3. Deterministic merge into canonical entities + global timeline.
4. Voice sheets for major characters.
5. Referential integrity validation, then write human-reviewable JSON.

Runs entirely on the local model (sequential; Ollama serializes per-model
anyway and the system-prompt KV cache stays warm across chapters).
Intermediate results are cached to data/world/<book>/ so re-runs skip finished passes.
"""

import json
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel
from rich.console import Console

from talecraft.compiler.curation import NOT_A_CHARACTER, Curation, load_curation
from talecraft.compiler.gutenberg import Chapter, load_chapters
from talecraft.compiler.prompts import (
    ALIAS_RESOLUTION_SYSTEM,
    CHAPTER_EXTRACTION_SYSTEM,
    HINTS_SYSTEM,
    VOICE_SHEET_SYSTEM,
)
from talecraft.config import DATA_DIR
from talecraft.llm.client import (
    StructuredRequest,
    parse_structured,
    run_many,
)
from talecraft.world.schema import (
    AliasResolution,
    BeatHint,
    ChapterExtraction,
    ChapterMeta,
    Character,
    Location,
    TimelineEvent,
    VoiceSheet,
    WorldBible,
)

console = Console()

#: Characters appearing in at least this many chapters get a voice sheet.
VOICE_SHEET_MIN_CHAPTERS = 3


def world_dir(book: str) -> Path:
    d = DATA_DIR / "world" / book.replace("-", "_")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Pass 1: per-chapter extraction
# ---------------------------------------------------------------------------


def extract_chapters(
    book: str, chapters: list[Chapter], *, title: str
) -> dict[int, ChapterExtraction]:
    cache = world_dir(book) / "chapter_extractions.json"
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return {int(k): ChapterExtraction.model_validate(v) for k, v in raw.items()}

    requests = [
        StructuredRequest(
            custom_id=f"ch-{c.number}",
            output_format=ChapterExtraction,
            system=CHAPTER_EXTRACTION_SYSTEM,
            user=(
                f"Book: {title}. Chapter {c.number}: {c.title} ({c.part}).\n\n"
                f"<chapter_text>\n{c.text}\n</chapter_text>"
            ),
        )
        for c in chapters
    ]
    console.print(f"Extracting {len(requests)} chapters on the local model...")
    results = run_many(
        requests,
        on_progress=lambda done, total, cid, usage: console.print(
            f"  [{done}/{total}] {cid}: {usage.output_tokens} tokens "
            f"in {usage.duration_ms / 1000:.1f}s"
        ),
    )
    extractions: dict[int, ChapterExtraction] = {}
    for c in chapters:
        parsed = results.get(f"ch-{c.number}")
        if not isinstance(parsed, ChapterExtraction):
            raise RuntimeError(f"Chapter {c.number} extraction failed: {parsed}")
        extractions[c.number] = parsed

    cache.write_text(
        json.dumps({k: v.model_dump() for k, v in extractions.items()}, indent=2),
        encoding="utf-8",
    )
    return extractions


# ---------------------------------------------------------------------------
# Pass 2: alias resolution
# ---------------------------------------------------------------------------


def resolve_aliases(book: str, kind: str, names: list[str]) -> dict[str, str]:
    """Return mapping of raw name -> canonical name (LLM-assisted, cached)."""
    cache = world_dir(book) / f"aliases_{kind}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    resolution, _ = parse_structured(
        AliasResolution,
        system=ALIAS_RESOLUTION_SYSTEM,
        user=f"Entity kind: {kind}.\nNames observed across chapters:\n"
        + "\n".join(f"- {n}" for n in sorted(set(names))),
        role="compile",
    )
    mapping: dict[str, str] = {}
    for group in resolution.groups:
        mapping[group.canonical] = group.canonical
        for alias in group.aliases:
            mapping[alias] = group.canonical
    # Any name the LLM dropped maps to itself.
    for n in names:
        mapping.setdefault(n, n)
    cache.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


# ---------------------------------------------------------------------------
# Pass 3: deterministic merge
# ---------------------------------------------------------------------------


def merge(
    book: str,
    chapters: list[Chapter],
    extractions: dict[int, ChapterExtraction],
    curation: Curation | None = None,
) -> WorldBible:
    curation = curation or Curation()
    char_names = [
        c.name for e in extractions.values() for c in e.characters
    ] + [a for e in extractions.values() for c in e.characters for a in c.aliases]
    loc_names = [loc.name for e in extractions.values() for loc in e.locations]

    char_map = resolve_aliases(book, "character", char_names)
    loc_map = resolve_aliases(book, "location", loc_names)

    def canon_char(name: str, chapter: int) -> str:
        return curation.canonical(name, chapter, char_map)

    def canon_loc(name: str) -> str:
        return loc_map.get(name, name)

    characters: dict[str, Character] = {}
    locations: dict[str, Location] = {}
    timeline: list[TimelineEvent] = []
    idx = 0

    for ch in chapters:
        ext = extractions[ch.number]
        for cc in ext.characters:
            canonical = canon_char(cc.name, ch.number)
            if canonical == NOT_A_CHARACTER:
                continue
            entry = characters.setdefault(canonical, Character(canonical_name=canonical))
            for alias in [cc.name, *cc.aliases]:
                # An alias the curation assigns to someone else is not this character's.
                if canon_char(alias, ch.number) not in (canonical, alias):
                    continue
                if alias != canonical and alias not in entry.aliases:
                    entry.aliases.append(alias)
            if not entry.role:
                entry.role = cc.role
            for t in cc.traits:
                if t not in entry.traits:
                    entry.traits.append(t)
            if len(cc.speech_style) > len(entry.speech_style):
                entry.speech_style = cc.speech_style
            if not entry.first_chapter:
                entry.first_chapter = ch.number
            if ch.number not in entry.chapters:
                entry.chapters.append(ch.number)

        for cl in ext.locations:
            canonical = canon_loc(cl.name)
            entry = locations.setdefault(canonical, Location(canonical_name=canonical))
            if cl.name != canonical and cl.name not in entry.aliases:
                entry.aliases.append(cl.name)
            if len(cl.description) > len(entry.description):
                entry.description = cl.description
            if not entry.first_chapter:
                entry.first_chapter = ch.number
            if ch.number not in entry.chapters:
                entry.chapters.append(ch.number)

        for ev in ext.events:
            participants = {canon_char(p, ch.number) for p in ev.participants}
            witnesses = {canon_char(w, ch.number) for w in ev.witnesses} - participants
            timeline.append(
                TimelineEvent(
                    timeline_index=idx,
                    chapter=ch.number,
                    summary=curation.event_summaries.get(idx, ev.summary),
                    participants=sorted(participants - {NOT_A_CHARACTER}),
                    witnesses=sorted(witnesses - {NOT_A_CHARACTER}),
                    location=canon_loc(ev.location) if ev.location else "",
                    is_secret=ev.is_secret,
                )
            )
            idx += 1

    for entry in characters.values():
        curation.apply_character(entry)

    return WorldBible(
        book=book,
        title=curation.title or book.replace("-", " ").title(),
        meta=curation.meta,
        hints=curation.hints,
        chapters=[
            ChapterMeta(
                number=c.number,
                title=c.title,
                part=c.part,
                summary=extractions[c.number].summary,
                ambience=extractions[c.number].ambience,
            )
            for c in chapters
        ],
        characters=sorted(characters.values(), key=lambda c: c.first_chapter),
        locations=sorted(locations.values(), key=lambda loc: loc.first_chapter),
        timeline=timeline,
    )


# ---------------------------------------------------------------------------
# Pass 4: voice sheets
# ---------------------------------------------------------------------------


def build_voice_sheets(book: str, bible: WorldBible) -> list[VoiceSheet]:
    cache = world_dir(book) / "voice_sheets.json"
    if cache.exists():
        return [VoiceSheet.model_validate(v) for v in json.loads(cache.read_text("utf-8"))]

    majors = [c for c in bible.characters if len(c.chapters) >= VOICE_SHEET_MIN_CHAPTERS]
    console.print(f"Building voice sheets for {len(majors)} major characters...")

    def evidence(c: Character) -> str:
        events = [e.summary for e in bible.timeline if c.canonical_name in e.participants][:12]
        return (
            f"Character: {c.canonical_name} (aliases: {', '.join(c.aliases) or 'none'})\n"
            f"Role: {c.role}\nTraits: {', '.join(c.traits)}\n"
            f"Observed speech style: {c.speech_style}\n"
            f"Key events:\n" + "\n".join(f"- {s}" for s in events)
        )

    requests = [
        StructuredRequest(
            custom_id=f"vs-{i}",
            output_format=VoiceSheet,
            system=VOICE_SHEET_SYSTEM,
            user=evidence(c),
        )
        for i, c in enumerate(majors)
    ]
    results = run_many(requests)
    sheets: list[VoiceSheet] = []
    for i, c in enumerate(majors):
        parsed = results.get(f"vs-{i}")
        if not isinstance(parsed, VoiceSheet):
            console.print(f"[yellow]Voice sheet failed for {c.canonical_name}: {parsed}[/yellow]")
            continue
        sheets.append(parsed)

    cache.write_text(
        json.dumps([s.model_dump() for s in sheets], indent=2), encoding="utf-8"
    )
    return sheets


def build_hints(book: str, bible: WorldBible) -> list[BeatHint]:
    """Plain-language tiered hints per beat (one compile call per chapter, cached)."""
    cache = world_dir(book) / "hints.json"
    if cache.exists():
        return [BeatHint.model_validate(h) for h in json.loads(cache.read_text("utf-8"))["hints"]]

    class ChapterHints(BaseModel):
        hints: list[BeatHint]

    requests = []
    for ch in bible.chapters:
        beats = [ev for ev in bible.timeline if ev.chapter == ch.number]
        if not beats:
            continue
        requests.append(
            StructuredRequest(
                custom_id=f"hints-{ch.number}",
                output_format=ChapterHints,
                system=HINTS_SYSTEM,
                user=(
                    f"Book: {bible.title}. Protagonist: {bible.meta.protagonist or 'unknown'}.\n"
                    + "\n".join(f"{ev.timeline_index}. {ev.summary}" for ev in beats)
                ),
            )
        )
    hints: list[BeatHint] = []
    for parsed in run_many(requests).values():
        if isinstance(parsed, ChapterHints):
            hints.extend(parsed.hints)
    cache.write_text(
        json.dumps({"hints": [h.model_dump() for h in hints]}, indent=2), encoding="utf-8"
    )
    return hints


# ---------------------------------------------------------------------------
# Pass 5: validation + output
# ---------------------------------------------------------------------------


#: Issue prefixes that mean a speaker could end up with the wrong (or no) voice.
BLOCKING_ISSUES = ("unresolved character", "unvoiced character", "ambiguous alias")


class CompileError(RuntimeError):
    pass


def validate(bible: WorldBible) -> list[str]:
    """Referential integrity checks. Returns a list of human-readable issues."""
    issues: list[str] = []
    known_chars = {c.canonical_name for c in bible.characters}
    known_locs = {loc.canonical_name for loc in bible.locations}

    unknown_participants: dict[str, int] = defaultdict(int)
    for ev in bible.timeline:
        for name in [*ev.participants, *ev.witnesses]:
            if name not in known_chars:
                unknown_participants[name] += 1
        if ev.location and ev.location not in known_locs:
            issues.append(f"event {ev.timeline_index} (ch{ev.chapter}): unknown location "
                          f"'{ev.location}'")
    for name, count in sorted(unknown_participants.items(), key=lambda kv: -kv[1]):
        issues.append(f"unresolved character '{name}' referenced in {count} events")

    protagonists = bible.protagonist_names()
    voiced = {v.character for v in bible.voice_sheets}
    for c in bible.characters:
        if c.canonical_name.lower() not in protagonists and c.canonical_name not in voiced:
            issues.append(f"unvoiced character '{c.canonical_name}' has no voice sheet")

    owners: dict[str, set[str]] = defaultdict(set)
    for c in bible.characters:
        for name in [c.canonical_name, *c.aliases]:
            owners[name.lower()].add(c.canonical_name)
    for alias, names in sorted(owners.items()):
        if len(names) > 1:
            issues.append(f"ambiguous alias '{alias}' names {', '.join(sorted(names))}")

    if len(bible.chapters) != len({c.number for c in bible.chapters}):
        issues.append("duplicate chapter numbers")
    prev = -1
    for ev in bible.timeline:
        if ev.chapter < prev:
            issues.append(f"timeline not chapter-ordered at index {ev.timeline_index}")
            break
        prev = ev.chapter
    return issues


def blocking(issues: list[str]) -> list[str]:
    return [i for i in issues if i.startswith(BLOCKING_ISSUES)]


def compile_world(book: str, *, strict: bool = True) -> Path:
    out_dir = world_dir(book)
    curation = load_curation(out_dir)
    chapters = load_chapters(book)
    extractions = extract_chapters(book, chapters, title=curation.title or book)
    bible = merge(book, chapters, extractions, curation)
    roster = {c.canonical_name for c in bible.characters}
    bible.voice_sheets = curation.apply_voice_sheets(build_voice_sheets(book, bible), roster)
    if not bible.hints:
        bible.hints = build_hints(book, bible)

    issues = validate(bible)
    (out_dir / "validation_report.txt").write_text(
        "\n".join(issues) if issues else "clean", encoding="utf-8"
    )
    console.print(
        f"Compiled: {len(bible.characters)} characters, {len(bible.locations)} locations, "
        f"{len(bible.timeline)} events, {len(bible.voice_sheets)} voice sheets. "
        f"Validation issues: {len(issues)}"
    )
    if strict and (problems := blocking(issues)):
        raise CompileError(
            f"{len(problems)} unresolved cast issues (see validation_report.txt); fix them in "
            f"{out_dir / 'cast.json'} or pass --no-strict:\n" + "\n".join(problems)
        )
    (out_dir / "world_bible.json").write_text(
        bible.model_dump_json(indent=2), encoding="utf-8"
    )
    return out_dir / "world_bible.json"
