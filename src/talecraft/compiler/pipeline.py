"""World bible compilation pipeline.

Passes:
1. Per-chapter extraction (Batches API, structured outputs, adaptive thinking).
2. LLM-assisted alias resolution for characters and locations.
3. Deterministic merge into canonical entities + global timeline.
4. Voice sheets for major characters (Batches API).
5. Referential integrity validation, then write human-reviewable JSON.

Intermediate results are cached to data/world/<book>/ so re-runs skip finished passes.
"""

import json
from collections import defaultdict
from pathlib import Path

from rich.console import Console

from talecraft.compiler.gutenberg import Chapter, load_chapters
from talecraft.compiler.prompts import (
    ALIAS_RESOLUTION_SYSTEM,
    CHAPTER_EXTRACTION_SYSTEM,
    VOICE_SHEET_SYSTEM,
)
from talecraft.config import DATA_DIR
from talecraft.llm.client import (
    parse_batch_message,
    parse_structured,
    run_batch,
    structured_batch_request,
)
from talecraft.world.schema import (
    AliasResolution,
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
    book: str, chapters: list[Chapter], use_batches: bool = True
) -> dict[int, ChapterExtraction]:
    cache = world_dir(book) / "chapter_extractions.json"
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
        return {int(k): ChapterExtraction.model_validate(v) for k, v in raw.items()}

    extractions: dict[int, ChapterExtraction] = {}
    if use_batches:
        requests = [
            structured_batch_request(
                f"ch-{c.number}",
                ChapterExtraction,
                system=CHAPTER_EXTRACTION_SYSTEM,
                user=(
                    f"Book: Treasure Island. Chapter {c.number}: {c.title} ({c.part}).\n\n"
                    f"<chapter_text>\n{c.text}\n</chapter_text>"
                ),
            )
            for c in chapters
        ]
        console.print(f"Submitting batch of {len(requests)} chapter extractions...")
        results = run_batch(
            requests,
            on_status=lambda b: console.print(
                f"  batch {b.processing_status}: {b.request_counts.processing} processing"
            ),
        )
        for c in chapters:
            msg = results.get(f"ch-{c.number}")
            if isinstance(msg, str):
                raise RuntimeError(f"Chapter {c.number} extraction failed: {msg}")
            extractions[c.number] = parse_batch_message(msg, ChapterExtraction)
    else:
        for c in chapters:
            console.print(f"Extracting chapter {c.number}/{len(chapters)}...")
            parsed, _ = parse_structured(
                ChapterExtraction,
                system=CHAPTER_EXTRACTION_SYSTEM,
                user=(
                    f"Book: Treasure Island. Chapter {c.number}: {c.title} ({c.part}).\n\n"
                    f"<chapter_text>\n{c.text}\n</chapter_text>"
                ),
                thinking=True,
            )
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
        thinking=True,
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
) -> WorldBible:
    char_names = [
        c.name for e in extractions.values() for c in e.characters
    ] + [a for e in extractions.values() for c in e.characters for a in c.aliases]
    loc_names = [loc.name for e in extractions.values() for loc in e.locations]

    char_map = resolve_aliases(book, "character", char_names)
    loc_map = resolve_aliases(book, "location", loc_names)

    def canon_char(name: str) -> str:
        return char_map.get(name, name)

    def canon_loc(name: str) -> str:
        return loc_map.get(name, name)

    characters: dict[str, Character] = {}
    locations: dict[str, Location] = {}
    timeline: list[TimelineEvent] = []
    idx = 0

    for ch in chapters:
        ext = extractions[ch.number]
        for cc in ext.characters:
            canonical = canon_char(cc.name)
            entry = characters.setdefault(canonical, Character(canonical_name=canonical))
            for alias in [cc.name, *cc.aliases]:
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
            timeline.append(
                TimelineEvent(
                    timeline_index=idx,
                    chapter=ch.number,
                    summary=ev.summary,
                    participants=sorted({canon_char(p) for p in ev.participants}),
                    witnesses=sorted({canon_char(w) for w in ev.witnesses}),
                    location=canon_loc(ev.location) if ev.location else "",
                    is_secret=ev.is_secret,
                )
            )
            idx += 1

    return WorldBible(
        book=book,
        title="Treasure Island",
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


def build_voice_sheets(book: str, bible: WorldBible, use_batches: bool = True) -> list[VoiceSheet]:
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

    sheets: list[VoiceSheet] = []
    if use_batches and majors:
        requests = [
            structured_batch_request(
                f"vs-{i}", VoiceSheet, system=VOICE_SHEET_SYSTEM, user=evidence(c)
            )
            for i, c in enumerate(majors)
        ]
        results = run_batch(requests)
        for i, c in enumerate(majors):
            msg = results.get(f"vs-{i}")
            if isinstance(msg, str):
                console.print(f"[yellow]Voice sheet failed for {c.canonical_name}: {msg}[/yellow]")
                continue
            sheets.append(parse_batch_message(msg, VoiceSheet))
    else:
        for c in majors:
            parsed, _ = parse_structured(
                VoiceSheet, system=VOICE_SHEET_SYSTEM, user=evidence(c), thinking=True
            )
            sheets.append(parsed)

    cache.write_text(
        json.dumps([s.model_dump() for s in sheets], indent=2), encoding="utf-8"
    )
    return sheets


# ---------------------------------------------------------------------------
# Pass 5: validation + output
# ---------------------------------------------------------------------------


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
        issues.append(f"unknown character '{name}' referenced in {count} events")

    if len(bible.chapters) != len({c.number for c in bible.chapters}):
        issues.append("duplicate chapter numbers")
    prev = -1
    for ev in bible.timeline:
        if ev.chapter < prev:
            issues.append(f"timeline not chapter-ordered at index {ev.timeline_index}")
            break
        prev = ev.chapter
    return issues


def compile_world(book: str, use_batches: bool = True) -> Path:
    chapters = load_chapters(book)
    extractions = extract_chapters(book, chapters, use_batches=use_batches)
    bible = merge(book, chapters, extractions)
    bible.voice_sheets = build_voice_sheets(book, bible, use_batches=use_batches)

    issues = validate(bible)
    out_dir = world_dir(book)
    (out_dir / "world_bible.json").write_text(
        bible.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "validation_report.txt").write_text(
        "\n".join(issues) if issues else "clean", encoding="utf-8"
    )
    console.print(
        f"Compiled: {len(bible.characters)} characters, {len(bible.locations)} locations, "
        f"{len(bible.timeline)} events, {len(bible.voice_sheets)} voice sheets. "
        f"Validation issues: {len(issues)}"
    )
    return out_dir / "world_bible.json"
