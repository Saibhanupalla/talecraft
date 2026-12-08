"""FastAPI WebSocket voice sessions (Phase 5).

One WebSocket per play session, half-duplex:

client -> server
    JSON {"type": "start", "book": ..., "session_id": ...?, "new": bool?}  begin/resume
    JSON {"type": "text", "text": ...}                        typed input path
    JSON {"type": "continue"}                                 play the next story beat
    binary                                                    16 kHz float32 mono mic PCM

server -> client
    JSON {"type": "ready", "session_id": ...}
    JSON {"type": "voice", "id", "name", "initials", "hue"}    new speaker joined the roster
    JSON {"type": "situation", "location", "chapter", ...}    where you are in the story
    JSON {"type": "transcript", "text": ...}                  what ASR heard
    JSON {"type": "turn_lines", "lines": [...], "choices": [str]}  script + action chips
    JSON {"type": "chapter", "number", "title", "part"}        player crossed into a chapter
    JSON {"type": "line_begin", "speaker", "sample_rate"}
    binary                                                    float32 TTS PCM chunks
    JSON {"type": "line_end", "speaker": ...}
    JSON {"type": "ambience", "cue": ..., "description": ...} scene soundscape change
    JSON {"type": "timing", ...}                              per-stage latency (Phase 6)
    JSON {"type": "error", "message": ...}

The engine, ASR and TTS are synchronous; they run in worker threads so the
event loop keeps draining mic frames. Turns are strictly serial per session
(the client mutes its mic during playback anyway).

Latency budget instrumentation: ``eos_to_first_audio_ms`` measures end-of-speech
(VAD close) to the first TTS chunk hitting the socket — the roadmap gates
p95 < 2500 ms.
"""

import asyncio
import json
import time

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from talecraft.config import PROJECT_ROOT
from talecraft.engine.graph import run_turn
from talecraft.engine.prompts import CONTINUE_INPUT, OPENING_INPUT
from talecraft.engine.session import load_session, save_session
from talecraft.engine.state import GameState
from talecraft.voice.ambience import cue_for_chapter
from talecraft.world.loader import list_worlds, load_world

WEB_DIR = PROJECT_ROOT / "web"
STATIC_DIR = WEB_DIR / "static"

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
        self.detector = None  # UtteranceDetector, created after warm-up
        self.busy = False
        self.current_cue: str | None = None

    async def start(self, book: str, session_id: str | None, *, fresh: bool = False) -> None:
        from talecraft.voice import asr, tts
        from talecraft.voice.vad import UtteranceDetector

        resumed = False
        if session_id and not fresh:
            self.game = await asyncio.to_thread(load_session, session_id)
            resumed = self.game is not None and self.game.book == book
            if not resumed:
                self.game = None
        if self.game is None:
            self.game = GameState(book=book)

        await asyncio.to_thread(asr.warm_up)
        await asyncio.to_thread(tts.warm_up)
        self.detector = await asyncio.to_thread(UtteranceDetector)
        from talecraft.engine.speech import situation_payload
        from talecraft.voice.identity import speaker_card

        await self.ws.send_json(
            {"type": "ready", "session_id": self.game.session_id, "resumed": resumed}
        )
        await self.ws.send_json({"type": "voice", **speaker_card("narrator")})
        await self.ws.send_json({"type": "situation", **situation_payload(self.game)})
        await self._sync_ambience()
        if not resumed:
            await self._send_chapter_card()
            await self._play_turn(OPENING_INPUT, timings={})
        elif self.game.recent_turns:
            # Replay the last beat's text so a returning player sees where they were.
            last = self.game.recent_turns[-1]
            lines = [{**speaker_card(s.speaker), "text": s.text} for s in last.lines] or [
                {**speaker_card(last.speaker), "text": last.response}
            ]
            for line in lines:
                await self.ws.send_json({"type": "voice", **speaker_card(line["id"])})
            await self.ws.send_json({"type": "turn_lines", "lines": lines, "choices": []})

    async def _send_chapter_card(self) -> None:
        bible = load_world(self.game.book)
        meta = next((c for c in bible.chapters if c.number == self.game.chapter), None)
        if meta is None:
            return
        await self.ws.send_json(
            {"type": "chapter", "number": meta.number, "title": meta.title, "part": meta.part}
        )

    async def on_audio(self, frame: bytes) -> None:
        if self.busy or self.detector is None:
            return  # half-duplex: ignore mic while a turn is rendering
        pcm = np.frombuffer(frame, dtype=np.float32)
        utterances = await asyncio.to_thread(self.detector.feed, pcm)
        for utterance in utterances:
            await self._handle_utterance(utterance)

    async def _handle_utterance(self, utterance: np.ndarray) -> None:
        from talecraft.voice import asr

        eos = time.perf_counter()
        transcript = await asyncio.to_thread(asr.transcribe, utterance)
        if not transcript.text:
            return
        await self.ws.send_json({"type": "transcript", "text": transcript.text})
        await self._play_turn(
            transcript.text,
            timings={"asr_ms": round(transcript.duration_ms, 1)},
            eos_time=eos,
        )

    async def on_text(self, text: str) -> None:
        if self.game is None:
            return  # session not started yet
        await self.ws.send_json({"type": "transcript", "text": text})
        await self._play_turn(text, timings={}, eos_time=time.perf_counter())

    async def on_continue(self) -> None:
        if self.game is None:
            return
        await self.ws.send_json({"type": "transcript", "text": "▶ continue"})
        await self._play_turn(CONTINUE_INPUT, timings={}, eos_time=time.perf_counter())

    async def _play_turn(
        self, player_input: str, *, timings: dict, eos_time: float | None = None
    ) -> None:
        from talecraft.voice import tts

        self.busy = True
        try:
            chapter_before = self.game.chapter
            result = await asyncio.to_thread(run_turn, self.game, player_input)
            from talecraft.engine.speech import situation_payload
            from talecraft.voice.identity import speaker_card

            bible = load_world(self.game.book)
            if self.game.chapter != chapter_before:
                await self._send_chapter_card()
            lines = result.get("lines") or [
                {
                    "speaker": result.get("speaker", "narrator"),
                    "text": result.get("output_text", ""),
                }
            ]
            payload_lines = []
            seen: set[str] = set()
            for line in lines:
                card = speaker_card(line["speaker"])
                if line["speaker"] not in seen:
                    await self.ws.send_json({"type": "voice", **card})
                    seen.add(line["speaker"])
                payload_lines.append({**card, "text": line["text"]})
            await self.ws.send_json({"type": "situation", **situation_payload(self.game)})
            await self.ws.send_json(
                {
                    "type": "turn_lines",
                    "lines": payload_lines,
                    "choices": result.get("choices") or [],
                }
            )

            first_audio_ms = None
            tts_ms = 0.0
            for line in lines:
                text = (line.get("text") or "").strip()
                if not text:
                    continue
                speaker = line["speaker"]
                preset = tts.preset_for(bible, speaker)
                await self.ws.send_json(
                    {
                        "type": "line_begin",
                        "speaker": speaker,
                        "sample_rate": tts.TTS_SAMPLE_RATE,
                    }
                )
                iterator = tts.synthesize_stream(text, preset)
                while True:
                    chunk = await asyncio.to_thread(next, iterator, None)
                    if chunk is None:
                        break
                    tts_ms += chunk.duration_ms
                    await self.ws.send_bytes(chunk.pcm.tobytes())
                    if first_audio_ms is None and eos_time is not None:
                        first_audio_ms = (time.perf_counter() - eos_time) * 1000
                await self.ws.send_json({"type": "line_end", "speaker": speaker})

            await self._sync_ambience()
            await asyncio.to_thread(save_session, self.game)

            timings.update(
                {
                    "engine": result.get("trace", {}),
                    "tts_ms": round(tts_ms, 1),
                }
            )
            if first_audio_ms is not None:
                timings["eos_to_first_audio_ms"] = round(first_audio_ms, 1)
            await self.ws.send_json({"type": "timing", **timings})
        finally:
            self.busy = False

    async def _sync_ambience(self) -> None:
        bible = load_world(self.game.book)
        cue = cue_for_chapter(bible, self.game.chapter)
        if cue.cue != self.current_cue:
            self.current_cue = cue.cue
            await self.ws.send_json(
                {"type": "ambience", "cue": cue.cue, "description": cue.description}
            )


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
                event = json.loads(raw)
                if event.get("type") == "start":
                    await session.start(
                        event.get("book", "treasure-island"),
                        event.get("session_id"),
                        fresh=bool(event.get("new")),
                    )
                elif event.get("type") == "text" and event.get("text"):
                    await session.on_text(event["text"])
                elif event.get("type") == "continue":
                    await session.on_continue()
    except WebSocketDisconnect:
        pass
    finally:
        if session.game is not None:
            await asyncio.to_thread(save_session, session.game)


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)
