# Changelog

All notable changes to Talecraft are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); entries are grouped by date,
newest first, with short commit hashes.

## 2026-11-30

### Fixed

- **CI `evals` job never completed.** It had failed on every run since 2026-07-15
  (run 34315939026 is the latest example). `get_conn()` called pgvector's
  `register_vector()` as soon as it connected. On the fresh `pgvector/pgvector:pg17` service
  database that raised `psycopg.ProgrammingError: vector type not found in the database`,
  because `CREATE EXTENSION IF NOT EXISTS vector` only ran later, during schema setup. It
  worked locally only because the local database already had the extension. `get_conn()`
  now creates and commits the extension before registering the type. Added a unit test for
  the order.
- **CI "Install Ollama" step.** The install script already starts Ollama as a service, so
  the extra `ollama serve &` failed with `bind: address already in use`. The step now waits
  for `localhost:11434/api/tags` to respond and starts `ollama serve` only if nothing comes
  up. A fixed `sleep 5` used to do the waiting.
- **`talecraft fetch` when gutenberg.org is down.** With the first two fixes in place, CI
  failed at `fetch` with a 503 from `www.gutenberg.org`, which was down for every URL.
  `fetch_text()` now falls back to the PGLAF mirror (`gutenberg.pglaf.org`, same
  `pg120.txt`; it segments into the same 34 chapters). CI also caches `data/gutenberg/`.
- README: the evals section said "four CI-gated tracks", but CI gates only retrieval and
  intents. The README now says so.

### Measured today (local runs, no code changes)

- **Retrieval:** hit@5 15/15 with `BAAI/bge-m3`. The `bge-small-en-v1.5` model used in CI
  scores 13/15. It misses "Jim travels to Bristol to join the ship's crew" (ch7) and "Jim
  hides in the apple barrel and overhears the mutiny plot" (ch11).
- **Intents:** 16/18 with `qwen2.5:3b`, identical across 3 runs. Two misses: "say that
  again" is classified as `ask_narrator` instead of `meta_repeat` (a replay), and "hide
  behind the barrels" is classified as `move` instead of `other`. There is no hide intent.
- **Canon and state:** canon 6/6 and state invariants 24/24 come from the local run on
  2026-07-13 (`evals/report.json`). These tracks did not run today.

### Known issues

- **The CI intents gate is flaky.** With the fixes above, the `evals` job runs end to end.
  Retrieval is steady at 13/15 = 0.87 (gate 0.80). Intents sit right on the 0.85 gate. Run
  46362124513 scored 15/18 = 0.83 and failed, because "how do I play this game?" was
  classified as `ask_narrator` instead of `meta_help`. The next run, 46362726631, scored
  16/18 = 0.89 and passed, with the same two misses as the local runs.
- End-of-speech-to-first-audio latency (`eos_to_first_audio_ms`) is computed and sent to
  the browser, but it is not saved to `turn_metrics`. The README's p95 < 2.5 s figure is a
  target, not a measurement.
- Engine time per turn (`turn_metrics.total_ms`) over the 63 recorded turns
  (2026-07-13 → 2026-09-09) is p50 3.9 s and p95 38.5 s.
- The LangGraph engine has 5 nodes (`parse_intent`, `game_master`, `cast`, `meta`,
  `chronicler`), but any one turn passes through at most 3 of them.
- Retrieval scoping filters on position, secrecy, and presence. There is no location filter.

## 2026-09-09

### Added

- `3f61985` **Hybrid LLM routing.** When `OPENAI_API_KEY` is set, Game Master and Cast turns
  go to OpenAI (`gpt-4o-mini`). Intent parsing and world compilation stay on local Ollama.
- `3f61985` **Multi-voice turns.** The Game Master writes a per-speaker script
  (`SpokenLine`), and the server streams each line in its own Kokoro voice. The web UI adds
  a voice roster with a stable avatar per speaker and a situation bar showing location,
  chapter, beat progress, and cast.
- `3f61985` **Story director** (`engine/director.py`). The GM gets the next canonical beat
  every turn. It steers normally, switches to nudging after two stalled turns, and performs
  the beat on "continue". There is a new `continue` intent ("go on", "next"), Continue and
  Hint buttons, and `/next` and `/hint` in the REPL. The opening turn skips the intent
  classifier.
- `3f61985` Tests for LLM routing, speech-line helpers, speaker identity, and the director.

## 2026-07-15

### Added

- `9540790` **Local voice loop.** The browser mic streams over WebSocket (FastAPI,
  `api/server.py`). The server runs Silero VAD, faster-whisper (distil-small.en) speech
  recognition, and Kokoro TTS streamed sentence by sentence. Voices are cast
  deterministically from the compiled `tts_profile` sheets. Includes a single-file web
  client (`web/index.html`) and `talecraft voice` / `voice-setup` commands.
- `9540790` **Soundscapes.** Each chapter's compiled `ambience` maps to keyword-scored cues.
  The browser renders them procedurally with WebAudio and crossfades between them.
- `9540790` **Observability** (`obs.py`). Per-turn stage spans with token usage, saved to a
  `turn_metrics` table, plus a `talecraft stats` dashboard and optional Langfuse export.
- `9540790` Compiled Treasure Island world bible committed under `data/world/treasure_island/`.

### Changed

- `9540790` Runtime moved from the Anthropic API to local Ollama (`qwen2.5:14b` /
  `qwen2.5:3b`), and the README no longer assumes cloud APIs.
- `9540790` CI evals run fully locally: Ollama with `qwen2.5:3b` plus a pgvector service
  container, gating retrieval and intents. The `evals` job has failed on every run since
  this change; see the 2026-11-30 fixes.

## 2026-07-02

### Added

- `cabb7ec` **Initial release.**
  - Project Gutenberg ingestion with deterministic chapter segmentation. It handles bare
    roman-numeral headings and the misprinted chapter XVII.
  - Five-pass world bible compiler (extraction, alias resolution, merge, voice sheets,
    validation) with schema-constrained outputs, run through the Anthropic Batches API.
  - Postgres + pgvector chunk store with `bge-m3` embeddings and per-character knowledge
    scoping for retrieval.
  - LangGraph game engine (Intent, Game Master, Cast, Chronicler) with prompt caching,
    Postgres session persistence, and a text-mode REPL (`talecraft play`).
  - Eval harness with retrieval, intents, canon judge, and state invariants tracks, plus
    golden sets.
  - GitHub Actions: lint and unit tests, plus an evals job that was skipped when no
    `ANTHROPIC_API_KEY` secret was set.
