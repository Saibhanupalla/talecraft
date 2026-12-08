"""FastAPI WebSocket play sessions.

One WebSocket per play session. Turns run one at a time per session, in a task beside the
receive loop, so the socket keeps answering (and rejecting) frames while a turn renders.

client -> server (JSON unless noted)
    {"type": "start", "book", "session_id"?, "new"?, "voice"?}  begin or resume a game
    {"type": "text", "text"}                                   typed input
    {"type": "continue"} | {"type": "hint"} | {"type": "undo"} | {"type": "repeat"}
    {"type": "retry"}                                          replay the input that failed
    {"type": "settings", "voice"?: bool}                       spoken output on/off
    {"type": "mic", "on": bool}                                warm up / release voice input
    binary                                                     16 kHz float32 mono mic PCM

server -> client
    {"type": "ready", "session_id", "resumed", "book", "recap", "voice"}
    {"type": "voice", "id", "name", "initials", "hue", "kind"}  speaker card (first sighting)
    {"type": "situation", "location", "chapter", ...}          where you are in the story
    {"type": "thinking", "cue": "page"}                        input received; play a cue
    {"type": "transcript", "text"}                             what was heard / typed
    {"type": "line", "index", "speaker", "text"}               one line, as soon as written
    {"type": "line_begin", "speaker", "sample_rate"}, binary float32 PCM, {"type": "line_end"}
    {"type": "turn_lines", "lines", "choices", "replay"?}      the complete turn + action chips
    {"type": "chapter", "number", "title", "part"}             crossed into a new chapter
    {"type": "ambience", "cue", "description"}                 scene soundscape change
    {"type": "mic", "on"}                                      voice input ready / released
    {"type": "timing", ...}                                    per-stage latency (debug view)
    {"type": "error", "code", "message", "retryable"}          something failed; socket stays open

Latency: ``eos_to_first_audio_ms`` is end-of-speech (VAD close, or the moment typed input
arrives) to the first TTS chunk on the socket; ``first_line_ms`` is input to the first
narration line. Both are stored in ``turn_metrics`` for ``talecraft stats``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from talecraft import obs
from talecraft.config import PROJECT_ROOT, settings
from talecraft.engine.graph import run_turn
from talecraft.engine.prompts import CONTINUE_INPUT, OPENING_INPUT
from talecraft.engine.session import load_session, save_session
from talecraft.engine.speech import situation_payload
from talecraft.engine.state import GameState
from talecraft.voice.ambience import cue_for_chapter
from talecraft.voice.identity import speaker_card
from talecraft.world.loader import list_worlds, load_world

log = logging.getLogger("talecraft.server")

WEB_DIR = PROJECT_ROOT / "web"
STATIC_DIR = WEB_DIR / "static"
MAX_INPUT_CHARS = 500

#: In-world wording for failures. ``retryable`` tells the client to offer "Try again".
ERRORS: dict[str, tuple[str, bool]] = {
    "llm": ("The narrator lost the thread. Try again.", True),
    "asr": ("The words were lost on the wind. Say it again, or type it.", True),
    "tts": ("The voices have gone hoarse. The story carries on in text.", False),
    "voice_unavailable": ("Voices are unavailable right now. You can still read and type.", False),
    "busy": ("One moment: the story is still being told.", True),
    "not_started": ("The book isn't open yet.", False),
    "bad_frame": ("That message could not be understood.", False),
    "unknown_book": ("That book isn't on the shelf.", False),
    "too_long": (f"That's a lot at once. Keep it under {MAX_INPUT_CHARS} characters.", False),
    "internal": ("Something went wrong backstage. Try again.", True),
}

app = FastAPI(title="Talecraft voice server")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/manifest.webmanifest")
async def manifest() -> FileResponse:
    return FileResponse(WEB_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js")
async def service_worker() -> FileResponse:
    return FileResponse(WEB_DIR / "sw.js", media_type="application/javascript")


STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


@app.get("/api/books")
async def books() -> dict:
    return {"books": await asyncio.to_thread(list_worlds)}


class VoiceSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.game: GameState | None = None
        self.detector = None  # UtteranceDetector, created when the mic is turned on
        self.voice_out = True
        self.current_cue: str | None = None
        self.turn_task: asyncio.Task | None = None
        self.last_failed: str | None = None
        self.announced: set[str] = set()

    # -- plumbing -----------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.turn_task is not None and not self.turn_task.done()

    async def send(self, payload: dict[str, Any]) -> None:
        await self.ws.send_json(payload)

    async def error(self, code: str, detail: str | None = None) -> None:
        message, retryable = ERRORS.get(code, ERRORS["internal"])
        payload = {"type": "error", "code": code, "message": message, "retryable": retryable}
        if detail:
            payload["detail"] = detail
        with contextlib.suppress(Exception):
            await self.send(payload)

    def spawn(self, work: Awaitable[None]) -> bool:
        """Run a turn in the background; False (and a busy error) if one is running."""
        if self.busy:
            asyncio.ensure_future(self.error("busy"))
            if asyncio.iscoroutine(work):
                work.close()
            return False
        self.turn_task = asyncio.ensure_future(self._guard(work))
        return True

    async def _guard(self, work: Awaitable[None]) -> None:
        try:
            await work
        except (WebSocketDisconnect, RuntimeError) as exc:
            if not _is_closed(exc):
                log.exception("turn failed")
                await self.error("internal")
        except Exception:  # noqa: BLE001 - a failed turn must never kill the socket
            log.exception("turn failed")
            await self.error("internal")

    async def save(self) -> None:
        if self.game is None:
            return
        try:
            await asyncio.to_thread(save_session, self.game)
        except Exception:  # noqa: BLE001 - keep playing; the next save may succeed
            log.exception("session save failed")

    # -- lifecycle ------------------------------------------------------------------------

    async def start(self, book: str, session_id: str | None, *, fresh: bool, voice: bool) -> None:
        try:
            await asyncio.to_thread(load_world, book)
        except FileNotFoundError:
            await self.error("unknown_book")
            return
        self.voice_out = voice
        self.announced.clear()
        self.current_cue = None
        game = None
        if session_id and not fresh:
            try:
                game = await asyncio.to_thread(load_session, session_id)
            except Exception:  # noqa: BLE001 - a broken store should not block a new game
                log.exception("session load failed")
            if game is not None and game.book != book:
                game = None
        resumed = game is not None
        self.game = game or await asyncio.to_thread(GameState.new, book)

        if self.voice_out:
            await self._warm_tts()
        bible = load_world(book)
        await self.send(
            {
                "type": "ready",
                "session_id": self.game.session_id,
                "resumed": resumed,
                "voice": self.voice_out,
                "book": {"id": book, "title": bible.title, "author": bible.meta.author},
                "recap": self.game.rolling_summary if resumed else "",
            }
        )
        await self._announce("narrator")
        await self.send({"type": "situation", **situation_payload(self.game)})
        await self._sync_ambience()
        if not resumed:
            await self._send_chapter_card()
            await self._play_turn(OPENING_INPUT, eos_time=time.perf_counter())
        elif self.game.recent_turns:
            last = self.game.recent_turns[-1]
            raw = [(s.speaker, s.text) for s in last.lines] or [(last.speaker, last.response)]
            lines = []
            for speaker, text in raw:
                await self._announce(speaker)
                lines.append({**speaker_card(speaker), "text": text})
            await self.send(
                {"type": "turn_lines", "lines": lines, "choices": last.choices, "replay": True}
            )

    async def _warm_tts(self) -> None:
        from talecraft.voice import tts

        try:
            await asyncio.to_thread(tts.warm_up)
        except Exception:  # noqa: BLE001
            log.exception("TTS warm-up failed")
            self.voice_out = False
            await self.error("voice_unavailable")

    async def set_mic(self, on: bool) -> None:
        if not on:
            self.detector = None
            await self.send({"type": "mic", "on": False})
            return
        from talecraft.voice import asr
        from talecraft.voice.vad import UtteranceDetector

        try:
            await asyncio.to_thread(asr.warm_up)
            self.detector = await asyncio.to_thread(UtteranceDetector)
        except Exception:  # noqa: BLE001
            log.exception("ASR warm-up failed")
            self.detector = None
            await self.error("voice_unavailable")
            return
        await self.send({"type": "mic", "on": True})

    # -- input ------------------------------------------------------------------------------

    async def on_audio(self, frame: bytes) -> None:
        if self.busy or self.detector is None or self.game is None:
            return  # half-duplex: ignore the mic while a turn is rendering
        pcm = np.frombuffer(frame[: len(frame) - len(frame) % 4], dtype=np.float32)
        utterances = await asyncio.to_thread(self.detector.feed, pcm)
        if utterances:
            self.spawn(self._handle_utterance(utterances[0]))

    async def _handle_utterance(self, utterance: np.ndarray) -> None:
        from talecraft.voice import asr

        eos = time.perf_counter()
        await self.send({"type": "thinking", "cue": "page"})
        try:
            transcript = await asyncio.to_thread(asr.transcribe, utterance)
        except Exception:  # noqa: BLE001
            log.exception("ASR failed")
            await self.error("asr")
            return
        if not transcript.text:
            await self.error("asr")
            return
        await self.send({"type": "transcript", "text": transcript.text})
        await self._play_turn(
            transcript.text, timings={"asr_ms": round(transcript.duration_ms, 1)}, eos_time=eos
        )

    def on_input(self, text: str, *, echo: str | None = None) -> None:
        self.spawn(self._typed(text, echo or text))

    async def _typed(self, text: str, echo: str) -> None:
        eos = time.perf_counter()
        await self.send({"type": "thinking", "cue": "page"})
        await self.send({"type": "transcript", "text": echo})
        await self._play_turn(text, eos_time=eos)

    # -- the turn -------------------------------------------------------------------------

    async def _announce(self, speaker: str) -> dict[str, Any]:
        card = speaker_card(speaker)
        if speaker not in self.announced:
            self.announced.add(speaker)
            await self.send({"type": "voice", **card})
        return card

    async def _play_turn(
        self, player_input: str, *, timings: dict | None = None, eos_time: float | None = None
    ) -> None:
        timings = dict(timings or {})
        eos_time = eos_time or time.perf_counter()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()

        def on_line(speaker: str, text: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (speaker, text))

        game = self.game
        chapter_before = game.chapter
        engine = asyncio.ensure_future(
            asyncio.to_thread(run_turn, game, player_input, on_line=on_line, persist_metrics=False)
        )
        engine.add_done_callback(lambda _f: queue.put_nowait(None))

        stats = {"first_line_ms": None, "first_audio_ms": None, "tts_ms": 0.0}
        sent: list[dict[str, Any]] = []
        while (item := await queue.get()) is not None:
            await self._emit_line(len(sent), *item, eos_time=eos_time, stats=stats, sent=sent)

        try:
            result = engine.result()
        except Exception:  # noqa: BLE001 - state was rolled back by run_turn
            log.exception("engine turn failed")
            self.last_failed = player_input
            await self.error("llm")
            return
        self.last_failed = None
        await self.save()

        for line in result["lines"][len(sent) :]:
            await self._emit_line(
                len(sent), line["speaker"], line["text"], eos_time=eos_time, stats=stats, sent=sent
            )
        if game.chapter != chapter_before:
            await self._send_chapter_card()
        await self.send({"type": "situation", **situation_payload(game)})
        await self.send(
            {"type": "turn_lines", "lines": sent, "choices": result.get("choices") or []}
        )
        await self._sync_ambience()

        timings.update({"engine": result.get("trace", {}), "tts_ms": round(stats["tts_ms"], 1)})
        for key in ("first_line_ms", "first_audio_ms"):
            if stats[key] is not None:
                timings["eos_to_first_audio_ms" if key == "first_audio_ms" else key] = round(
                    stats[key], 1
                )
        await self.send({"type": "timing", **timings})
        await asyncio.to_thread(
            obs.persist_turn,
            result["trace_obj"],
            eos_to_first_audio_ms=timings.get("eos_to_first_audio_ms"),
            first_line_ms=timings.get("first_line_ms"),
        )

    async def _emit_line(
        self,
        index: int,
        speaker: str,
        text: str,
        *,
        eos_time: float,
        stats: dict[str, Any],
        sent: list[dict[str, Any]],
    ) -> None:
        text = (text or "").strip()
        if not text:
            return
        card = await self._announce(speaker)
        if stats["first_line_ms"] is None:
            stats["first_line_ms"] = (time.perf_counter() - eos_time) * 1000
        line = {**card, "text": text}
        sent.append(line)
        await self.send({"type": "line", "index": index, **line, "speaker": speaker})
        if self.voice_out:
            await self._speak(speaker, text, eos_time=eos_time, stats=stats)

    async def _speak(self, speaker: str, text: str, *, eos_time: float, stats: dict) -> None:
        from talecraft.voice import tts

        bible = load_world(self.game.book)
        preset = tts.preset_for(bible, speaker)
        await self.send(
            {"type": "line_begin", "speaker": speaker, "sample_rate": tts.TTS_SAMPLE_RATE}
        )
        try:
            iterator = tts.synthesize_stream(text, preset)
            while (chunk := await asyncio.to_thread(next, iterator, None)) is not None:
                stats["tts_ms"] += chunk.duration_ms
                await self.ws.send_bytes(chunk.pcm.tobytes())
                if stats["first_audio_ms"] is None:
                    stats["first_audio_ms"] = (time.perf_counter() - eos_time) * 1000
        except (WebSocketDisconnect, RuntimeError) as exc:
            if _is_closed(exc):
                raise
            self._tts_failed()
            await self.error("tts")
        except Exception:  # noqa: BLE001
            self._tts_failed()
            await self.error("tts")
        await self.send({"type": "line_end", "speaker": speaker})

    def _tts_failed(self) -> None:
        log.exception("TTS failed; continuing in text")
        self.voice_out = False

    async def _send_chapter_card(self) -> None:
        bible = load_world(self.game.book)
        meta = next((c for c in bible.chapters if c.number == self.game.chapter), None)
        if meta is not None:
            await self.send(
                {"type": "chapter", "number": meta.number, "title": meta.title, "part": meta.part}
            )

    async def _sync_ambience(self) -> None:
        bible = load_world(self.game.book)
        cue = cue_for_chapter(bible, self.game.chapter)
        if cue.cue != self.current_cue:
            self.current_cue = cue.cue
            await self.send({"type": "ambience", "cue": cue.cue, "description": cue.description})

    # -- dispatch -------------------------------------------------------------------------

    async def handle(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "start":
            book = event.get("book") or settings().default_book
            session_id = event.get("session_id")
            if not isinstance(book, str) or not isinstance(session_id, str | None):
                await self.error("bad_frame")
                return
            self.spawn(
                self.start(
                    book,
                    session_id,
                    fresh=bool(event.get("new")),
                    voice=event.get("voice", True) is not False,
                )
            )
            return
        if kind == "settings":
            if "voice" in event:
                self.voice_out = bool(event["voice"])
                if self.voice_out and not self.busy:
                    await self._warm_tts()
            return
        if kind == "mic":
            await self.set_mic(bool(event.get("on")))
            return
        if self.game is None:
            await self.error("not_started")
            return
        if kind == "text":
            text = event.get("text")
            if not isinstance(text, str) or not text.strip():
                await self.error("bad_frame")
                return
            if len(text) > MAX_INPUT_CHARS:
                await self.error("too_long")
                return
            self.on_input(text.strip())
        elif kind == "continue":
            self.on_input(CONTINUE_INPUT, echo="Continue")
        elif kind == "hint":
            self.on_input("hint", echo="Hint")
        elif kind == "undo":
            self.on_input("go back", echo="Go back")
        elif kind == "repeat":
            self.on_input("say that again", echo="Say that again")
        elif kind == "retry":
            if self.last_failed is None:
                await self.error("bad_frame", "nothing to retry")
            else:
                self.on_input(self.last_failed)
        else:
            await self.error("bad_frame", f"unknown type {kind!r}")


def _is_closed(exc: BaseException) -> bool:
    if isinstance(exc, WebSocketDisconnect):
        return True
    text = str(exc)
    return "close message has been sent" in text or "not connected" in text.lower()


def parse_frame(raw: str) -> dict[str, Any] | None:
    try:
        event = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return event if isinstance(event, dict) else None


@app.websocket("/ws")
async def voice_ws(ws: WebSocket) -> None:
    await ws.accept()
    session = VoiceSession(ws)
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if (data := message.get("bytes")) is not None:
                await session.on_audio(data)
            elif (raw := message.get("text")) is not None:
                event = parse_frame(raw)
                if event is None:
                    await session.error("bad_frame", "expected a JSON object")
                    continue
                await session.handle(event)
    except WebSocketDisconnect:
        pass
    finally:
        if session.turn_task is not None:
            with contextlib.suppress(Exception):
                await session.turn_task
        await session.save()


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)
