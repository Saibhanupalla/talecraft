"""FastAPI WebSocket voice sessions (Phase 5).

One WebSocket per play session, half-duplex:

client -> server
    JSON {"type": "start", "book": ..., "session_id": ...?}   begin/resume
    JSON {"type": "text", "text": ...}                        typed input path
    binary                                                    16 kHz float32 mono mic PCM

server -> client
    JSON {"type": "ready", "session_id": ...}
    JSON {"type": "transcript", "text": ...}                  what ASR heard
    JSON {"type": "turn_text", "speaker": ..., "text": ...}   engine reply text
    JSON {"type": "audio_begin", "speaker": ..., "sample_rate": 24000}
    binary                                                    float32 TTS PCM chunks
    JSON {"type": "audio_end"}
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
from talecraft.engine.repl import OPENING_INPUT
from talecraft.engine.session import load_session, save_session
from talecraft.engine.state import GameState
from talecraft.voice.ambience import cue_for_chapter
from talecraft.world.loader import load_world

WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(title="Talecraft voice server")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if (WEB_DIR / "static").exists():  # pragma: no cover - optional assets
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


class VoiceSession:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.game: GameState | None = None
        self.detector = None  # UtteranceDetector, created after warm-up
        self.busy = False
        self.current_cue: str | None = None

    async def start(self, book: str, session_id: str | None) -> None:
        from talecraft.voice import asr, tts
        from talecraft.voice.vad import UtteranceDetector

        resumed = False
        if session_id:
            self.game = await asyncio.to_thread(load_session, session_id)
            resumed = self.game is not None
        if self.game is None:
            self.game = GameState(book=book)

        await asyncio.to_thread(asr.warm_up)
        await asyncio.to_thread(tts.warm_up)
        self.detector = await asyncio.to_thread(UtteranceDetector)
        await self.ws.send_json({"type": "ready", "session_id": self.game.session_id})
        await self._sync_ambience()
        if not resumed:
            await self._play_turn(OPENING_INPUT, timings={})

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

    async def _play_turn(
        self, player_input: str, *, timings: dict, eos_time: float | None = None
    ) -> None:
        from talecraft.voice import tts

        self.busy = True
        try:
            result = await asyncio.to_thread(run_turn, self.game, player_input)
            speaker = result.get("speaker", "narrator")
            text = result.get("output_text", "")
            await self.ws.send_json({"type": "turn_text", "speaker": speaker, "text": text})

            bible = load_world(self.game.book)
            preset = tts.preset_for(bible, speaker)
            await self.ws.send_json(
                {"type": "audio_begin", "speaker": speaker, "sample_rate": tts.TTS_SAMPLE_RATE}
            )
            first_audio_ms = None
            tts_ms = 0.0

            # Stream sentence-by-sentence: render each chunk in a thread and
            # ship it immediately so playback starts before synthesis finishes.
            iterator = tts.synthesize_stream(text, preset)
            while True:
                chunk = await asyncio.to_thread(next, iterator, None)
                if chunk is None:
                    break
                tts_ms += chunk.duration_ms
                await self.ws.send_bytes(chunk.pcm.tobytes())
                if first_audio_ms is None and eos_time is not None:
                    first_audio_ms = (time.perf_counter() - eos_time) * 1000
            await self.ws.send_json({"type": "audio_end"})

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
                        event.get("book", "treasure-island"), event.get("session_id")
                    )
                elif event.get("type") == "text" and event.get("text"):
                    await session.on_text(event["text"])
    except WebSocketDisconnect:
        pass
    finally:
        if session.game is not None:
            await asyncio.to_thread(save_session, session.game)


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)
