# Talecraft — V2 PRD

**Status:** Approved for planning, not started · **Owner:** Sai Bhanu Palla · **Written:** 2026-12-08
**Design reference:** [`docs/v2/concept.jpg`](docs/v2/concept.jpg)

---

## 1. Summary

Talecraft lets you play inside a classic book. An offline compiler turns a public-domain novel into a typed world
bible; at play time a LangGraph engine narrates, voices each character, and keeps every character to what they could
plausibly know at that point in the story. You speak or type; the story answers in a cast of voices.

V2 makes it a **polished, playable demo** of one book (Treasure Island) that a recruiter can start in 10 seconds
from a link, and that a developer can install and run with Ollama (free, local) or their own API key.
It is not a commercial launch. Running cost must stay at **$0/month**.

| Path | Who | How |
|---|---|---|
| **Try it live** | Recruiters, friends | Open the link, press **Begin**. Text mode by default; voice is one tap away. No sign-up. |
| **Run your own** | Developers | `git clone` → `cp .env.example .env` → choose **local** (Ollama) or **API** (Groq/OpenAI key) → `docker compose up`. |

## 2. Goals and non-goals

### Goals
1. The first minute is magical: fast first line, the right voices, a beautiful book-like screen.
2. Every turn feels responsive: first audio/text within ~3 s typically.
3. It never breaks silently: errors are explained and the game reconnects.
4. Playable without a microphone (suggested actions + typing).
5. A free hosted demo with hard limits, and a clean one-command self-install.
6. CI green and stable, with honest eval claims.

### Non-goals (V2)
- Accounts, payments, multiple save slots across devices.
- More books (V2 ships **one** excellent book; the code must make a second book a data change — see GEN-1).
- Classroom/teacher mode, language-learner features, multilingual voices.
- Barge-in (interrupting the narrator mid-sentence).

## 3. Constraints

- **Cost:** $0.
  - **Live demo:** a **Hugging Face Space** (Docker, free CPU: ~2 vCPU, 16 GB RAM; sleeps when idle) running the
    FastAPI/WebSocket server, faster-whisper, Silero VAD, Kokoro TTS and the query-embedding model on CPU.
  - **LLM:** **Groq free tier** (fast Llama-class models) for intent, narration and dialogue in the hosted demo.
  - **Database:** **Neon free Postgres** with pgvector (chunks, sessions, metrics).
- **Self-install:** Ollama locally (existing path) or any OpenAI-compatible API key (OpenAI, Groq).
- **Licensing:** `qwen2.5:3b` uses a non-commercial research licence — not used in the hosted demo; document model
  licences (Kokoro Apache-2.0, bge-m3 MIT, distil-whisper MIT, Silero MIT, Qwen2.5-14B Apache-2.0).
- **Tests never call real LLMs** or download large models.
- **Secrets** only via env/host secrets. Never commit or print them.

## 4. Current state (audited 2026-12-08)

- **Engine:** solid. Per-turn LangGraph: `parse_intent` (3B) → `cast` / `game_master` / `meta` → `chronicler`.
  Knowledge-scoped retrieval for NPCs (position, secrecy, presence gates). Director nudges after stalls.
  Autosave to Postgres JSONB. Hybrid routing: GM/NPC via OpenAI `gpt-4o-mini` if a key is set, else Ollama 14B.
  **Claude is no longer used** (the GitHub description still says "Claude API").
- **Content:** one book, Treasure Island — 34 chapters, 35 characters, 32 locations, 192 timeline events.
- **Client:** one hand-written `web/index.html` (470 lines). Dark navy + amber "AI chat" look, emoji buttons,
  session ID and latency numbers visible to players, Treasure Island hard-coded, no onboarding, no ending screen.
- **Latency:** engine p50 3.9 s, **p95 38.5 s** (63 turns). GM output is structured JSON, so first audio waits for
  the whole turn.
- **Cast data quality:** duplicate characters ("Doctor" / "Doctor Livesey" / …, four "Dick"s), wrong merges
  ("John Hunter (Tom Redruth)"), **Billy Bones and Jim's mother have no voice sheet** (fall back to the narrator
  voice), **no female voice**, 42 unresolved character references in `validation_report.txt`.
- **Reliability:** server never sends `error` frames; exceptions in `_play_turn` kill the socket ("disconnected");
  unguarded `json.loads`; no auto-reconnect; new DB connection per call; no pooling.
- **Undo** (`meta_back`) only drops a transcript line; state isn't restored. Hints show raw compiler summaries.
- **Spoiler risk:** `world_digest()` puts all 34 chapter summaries into the GM system prompt.
- **Owner's uncommitted work in progress** (keep and finish it): `suggested_actions` → `choices` frames, `chapter`
  frames, `list_worlds()` + `GET /api/books`, `new` flag on `start`, resume replays last turn, PWA routes for
  `/manifest.webmanifest` and `/sw.js` (files don't exist yet). None is wired into the client.
- **CI:** lint + 37 unit tests; evals gate **retrieval and intents only** (canon and state are local-only). Intents
  gate is flaky (15–16/18 vs 0.85). Known misses: "say that again", "hide behind the barrels", "how do I play this game?".
- **Ops:** no Dockerfile/compose, server binds `127.0.0.1:8765`, no auth, no Origin check, no rate/cost limits,
  no moderation, no structured logging, `/health` checks nothing.

## 5. Requirements

Priority: **P0** must ship in V2 · **P1** should ship · **P2** nice to have.

### 5.1 Core experience (P0)

| ID | Requirement | Acceptance |
|---|---|---|
| CX-1 | **Fix the cast.** Deduplicate and merge characters correctly; every speaking character has a voice sheet; **Billy Bones, Mrs. Hawkins, Pew, Black Dog** voiced distinctly; at least one female voice. The compiler fails (or warns loudly in CI) when references are unresolved. | A test asserts every speaker in the opening chapters maps to a non-narrator preset; `validation_report.txt` has 0 unresolved speakers. |
| CX-2 | **Latency:** stream the first narration line as soon as it's available (e.g. generate a short "first beat" line first, or stream structured output and emit lines as each completes); play an immediate in-world cue (ambience swell / page-turn sound) when the player finishes speaking. Target: **first audio ≤ 3 s p50, ≤ 6 s p95** on the hosted demo. | Record and store `eos_to_first_audio_ms`; `talecraft stats` reports p50/p95. |
| CX-3 | **Errors:** server sends `{type:"error", message, retryable}` frames for LLM/ASR/TTS failures; the client shows an in-world message ("The narrator lost the thread — try again") with a retry; malformed frames are rejected without killing the socket. | Tests with a failing fake LLM. |
| CX-4 | **Reconnect:** client auto-reconnects with backoff and resumes the session. | Kill the server mid-game → client recovers. |
| CX-5 | **Undo restores state:** snapshot `GameState` per turn; "go back" restores location, inventory, timeline index, attitudes, divergences. | Test. |
| CX-6 | **Tiered hints:** first a gentle in-world nudge, then the explicit next beat; rewritten in plain language (precompute per timeline event). | — |
| CX-7 | **No spoilers to the GM:** GM digest includes only chapters up to the current position plus a non-spoiling outline. | Canon eval probe for future events passes. |
| CX-8 | **Intents:** add `hide/sneak`; fix "repeat" and "help"; grow the intents golden set to ≥ 40 cases. | Intents eval ≥ 0.9 and stable across 5 CI runs. |

### 5.2 Product shell (P0)

| ID | Requirement |
|---|---|
| PS-1 | **Landing / title screen:** book cover art, one-line pitch ("Step inside *Treasure Island*. Speak, and the story answers."), **Begin** and **Continue** (if a save exists), small "How it works" link. |
| PS-2 | **Text-first by default:** typing works immediately; a clear "Turn on voice" control explains mic use before asking for permission; voice output can be on/off independently. |
| PS-3 | **Suggested actions** (finish the owner's `choices` work): 2–3 chips under each turn; tap to play. |
| PS-4 | **Chapter title cards** (finish the owner's `chapter` work): full-width typographic card between chapters. |
| PS-5 | **Resume:** "Previously…" recap from `rolling_summary`; **New game** (sends `new: true`) with confirmation. |
| PS-6 | **Ending screen:** "Your voyage" — chapters reached, key choices, and **how your story diverged from the book** (from `divergences`), as a shareable image/card. |
| PS-7 | **Journal drawer:** current location, inventory, characters met, map of places visited. |
| PS-8 | **Settings:** text size, speech rate, voice output on/off, separate volume for voices and ambience, push-to-talk vs open mic. Persist in `localStorage`. |
| PS-9 | Remove session IDs and latency numbers from the player UI (keep behind `?debug=1`). |
| PS-10 | **"How it works"** page for recruiters: world-bible compile → knowledge-scoped retrieval → intent → narrate/dialogue → memory → voices, with the eval results and links to code. |

### 5.3 Design (P0) — see `docs/v2/concept.jpg`

**Direction:** the book is the interface. Warm paper (`#F3EEE4`) with subtle grain, ink black (`#141414`), **one**
accent (vermilion `#E2432A`). A high-contrast display serif for narration, a refined text serif, small caps for
chapter/location labels. Ink-etched illustrations (map, character portraits). No gradients, glassmorphism, neon or emoji.

| ID | Requirement |
|---|---|
| DS-1 | Build the client as a small modern frontend (Vite + TypeScript, vanilla or Preact/Svelte — keep it light) served by FastAPI; replaces the single `web/index.html`. |
| DS-2 | **Play screen layout:** current narration large (left two-thirds), speaker name in red small caps above quoted lines, earlier lines fading; right column with the ink map (dotted red path of places visited) and portraits of characters on stage (active speaker highlighted); centred mic button with a live waveform; suggested-action chips below. |
| DS-3 | **Illustrations:** consistent ink-engraving style for the map and ~8 main character portraits. Must be original or properly licensed (public-domain engravings, or generated and reviewed). Stored in `web/assets/`, optimised. |
| DS-4 | Self-hosted OFL fonts; design tokens as CSS variables; a dark "lantern-light" theme variant. |
| DS-5 | **States:** warm-up ("Raising the sails…" with real progress), thinking (animated quill/ink, not a status word), mic permission explainer and denied state with recovery steps, disconnected/reconnecting, demo limit reached, story complete. |
| DS-6 | **Accessibility (WCAG 2.2 AA):** transcript is an `aria-live` region; keyboard shortcuts (Space push-to-talk, C continue, H hint, U undo) with a help overlay; visible focus; reduced motion; captions always available; AA contrast. Blind and low-vision players are a primary audience for an audio game — test with VoiceOver. |
| DS-7 | **Mobile:** single-column layout, large touch targets, push-to-talk, iOS Safari audio unlock handled; installable PWA (`manifest.webmanifest`, `sw.js`, icons) caching the shell only. |

### 5.4 Hosted demo (P0)

| ID | Requirement |
|---|---|
| HD-1 | Provider abstraction supports any **OpenAI-compatible** endpoint (Groq, OpenAI, Ollama's `/v1`). Hosted demo: Groq for intent, GM and cast; Ollama not required. Remove the hard dependency on Ollama for the fast path. |
| HD-2 | **Neon** Postgres with pgvector via `DATABASE_URL`; connection pooling (psycopg pool); versioned schema init instead of `CREATE IF NOT EXISTS` on every save. Ship a script to load the precomputed Treasure Island chunks/embeddings so the Space never runs the compiler. |
| HD-3 | Docker image for the Space (port 7860) with Kokoro, whisper and the embedding model **baked in** (no downloads at start). Query embeddings must match the stored index model. |
| HD-4 | **Limits:** per browser session 30 turns/day, global daily turn cap, max input length, max session length; friendly "The crew is resting — come back tomorrow, or run it yourself" screen with the README link. |
| HD-5 | **Safety:** basic moderation on player input and model output (keyword + model-based where free), GM prompt keeps content to the book's tone, refuses off-topic/abusive requests in-world. |
| HD-6 | WebSocket hardening: Origin allow-list, frame size limits, rate limiting per connection, signed session token instead of a bare UUID. |
| HD-7 | Cold start: a static landing page loads instantly and shows "Waking the crew (~1 min)" while the Space starts; link to a 60-second gameplay video. |
| HD-8 | `/health` checks DB, LLM reachability and that models are loaded; structured JSON logging with request/session IDs. |

### 5.5 Run your own (P0)

| ID | Requirement |
|---|---|
| SH-1 | `docker compose up`: app + Postgres/pgvector; profile `local` adds Ollama. The compiled Treasure Island world and a DB seed (chunks + embeddings) ship with the repo or as a release asset, so users **never need to run the compiler**. |
| SH-2 | `.env.example` with two documented presets: **Local (free, private)** — Ollama models + hardware note (≈16 GB RAM or a GPU); **API** — `LLM_BASE_URL` + `LLM_API_KEY` for Groq/OpenAI. |
| SH-3 | `talecraft setup` downloads voice models with progress; `talecraft doctor` checks Python, DB, pgvector, LLM, models, audio and prints plain-language fixes. |
| SH-4 | README: "Try it live" + gameplay GIF/video; what it is (2 sentences); quick start (3 commands); local vs API mode; system requirements table; controls; how it works; troubleshooting; model and text licences. |
| SH-5 | Update the GitHub description (remove "Claude API"); repo topics and homepage. |
| SH-6 | A CI job that builds the Docker image and runs a scripted smoke game with a fake LLM and silent TTS. |

### 5.6 Generalisation (P1)

| ID | Requirement |
|---|---|
| GEN-1 | Remove Treasure Island/Jim Hawkins hard-coding from prompts (`engine/prompts.py`), `GameState` defaults, `speech.py` protagonists, compiler title, TTS accent defaults and the client. Book metadata (title, protagonist, accent, cover, palette) lives in the world bible. A second book becomes a data change. Do **not** ship a second book in V2. |

### 5.7 Quality (P0)

| ID | Requirement |
|---|---|
| QA-1 | Tests for the WebSocket protocol (start/new/resume/text/choices/chapter/error), session persistence, undo, limits, and the cast mapping — all with fake LLM/ASR/TTS. |
| QA-2 | CI gates retrieval and intents (stable); canon and state evals runnable in CI with a fake or small model, or the portfolio wording changes from "four eval tracks" to what CI actually gates. |
| QA-3 | Playwright smoke: landing → Begin → type a command → see narration → chips appear. |

## 6. Success metrics

- A new visitor hears or reads the first line within **10 s** of pressing Begin (warm Space).
- First audio ≤ 3 s p50, ≤ 6 s p95 per turn on the hosted demo.
- 20-turn scripted session: 0 errors, 0 wrong voices, 0 spoilers flagged by the canon probe.
- Lighthouse Accessibility ≥ 95; fully playable with keyboard only and with VoiceOver.
- `docker compose up` to first narrated line in ≤ 10 minutes on a 16 GB Mac (local) or ≤ 5 minutes (API mode).
- CI green 5 runs in a row.

## 7. Milestones

| # | Milestone | Contents | Estimate |
|---|---|---|---|
| M1 | Engine quality | CX-1…8, QA-1 (engine parts) | 6–8 days |
| M2 | Portable runtime | HD-1…3, HD-8, SH-1…3 | 4–5 days |
| M3 | Product shell + design | PS-1…10, DS-1…7 | 8–10 days |
| M4 | Hosted demo hardening | HD-4…7 | 2–3 days |
| M5 | Docs, CI, launch | SH-4…6, QA-2…3, README, portfolio link | 2–3 days |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Free Space CPU too slow for whisper + Kokoro + embeddings concurrently | Text-first default; smaller whisper; cache TTS for fixed lines; single-session queue with honest wait message. |
| Groq free-tier rate limits | HD-4 caps; short prompts; fallback to a second free model; demo-limit screen. |
| Neon free tier storage (0.5 GB) | Store only one book's chunks; prune old sessions/metrics nightly. |
| Illustrations look generic or have licence issues | Prefer public-domain 19th-century engravings (Treasure Island editions are PD); consistent treatment. |
| Structured-output streaming is hard | Two-step turn: fast first line, then the full structured turn. |

## 9. Decisions (2026-12-08)

1. Hosted LLM: **Groq free tier**; the implementer picks and documents the models (a fast small model for intent,
   a stronger one for GM/cast).
2. Portraits and map: **public-domain engravings** from historical Treasure Island editions, with a consistent treatment.
3. **Light theme only** in V2 (drop DS-4's dark variant).
4. The owner's uncommitted work in progress is **approved to build on and commit** (it is the first commit on `v2`).

## 10. Rules for whoever implements this

- The owner has uncommitted work in `src/talecraft/api/server.py`, `engine/graph.py`, `engine/prompts.py`,
  `engine/state.py`, `world/loader.py`, and untracked `evals/report.json`. This is in-progress V2 work (PS-3/4/5,
  `/api/books`, PWA routes). It is committed as the first commit on `v2` (approved); build on it rather than
  rewriting it. Never touch the owner's original checkout.
- Work on a branch `v2`; commit by milestone; stage files by explicit path.
- Add a dated entry to `CHANGELOG.md` per milestone (what changed, why, how verified).
- Never print or commit secrets. Tests must not call real LLMs or download large models.
- Do not deploy, force-push, or merge to `main` without the owner's go-ahead.
