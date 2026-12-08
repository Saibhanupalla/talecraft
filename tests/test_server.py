"""WebSocket protocol tests with fake LLM, ASR, TTS and session store (QA-1)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from talecraft.api import server
from talecraft.engine.state import Intent

from .fakes import FakeDetector, FakeLLM, FakeVoice, MemoryStore, gm, install_fake_llm


@pytest.fixture
def llm(monkeypatch) -> FakeLLM:
    return install_fake_llm(monkeypatch)


@pytest.fixture
def store(monkeypatch) -> MemoryStore:
    store = MemoryStore()
    monkeypatch.setattr(server, "save_session", store.save)
    monkeypatch.setattr(server, "load_session", store.load)
    return store


@pytest.fixture
def voice(monkeypatch) -> FakeVoice:
    from talecraft.voice import asr, tts, vad

    fake = FakeVoice()
    monkeypatch.setattr(tts, "warm_up", lambda: None)
    monkeypatch.setattr(tts, "synthesize_stream", fake.synthesize_stream)
    monkeypatch.setattr(asr, "warm_up", lambda: None)
    monkeypatch.setattr(asr, "transcribe", fake.transcribe)
    monkeypatch.setattr(vad, "UtteranceDetector", FakeDetector)
    return fake


@pytest.fixture
def client(llm, store, voice) -> TestClient:
    return TestClient(server.app)


class Conn:
    """Collects frames until a terminal frame type arrives."""

    def __init__(self, ws):
        self.ws = ws
        self.frames: list[dict[str, Any]] = []
        self.audio_chunks = 0

    def send(self, **payload: Any) -> None:
        self.ws.send_text(json.dumps(payload))

    def until(self, *types: str) -> list[dict[str, Any]]:
        got: list[dict[str, Any]] = []
        while True:
            message = self.ws.receive()
            if message.get("bytes") is not None:
                self.audio_chunks += 1
                continue
            frame = json.loads(message["text"])
            got.append(frame)
            self.frames.append(frame)
            if frame["type"] in types:
                return got

    def turn(self) -> list[dict[str, Any]]:
        return self.until("turn_lines", "error")


def kinds(frames: list[dict[str, Any]]) -> list[str]:
    return [f["type"] for f in frames]


def start(conn: Conn, **kw: Any) -> list[dict[str, Any]]:
    conn.send(type="start", book="treasure-island", **kw)
    return conn.until("turn_lines", "error")


def test_new_game_streams_opening_with_voices_and_choices(client, voice):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        frames = start(conn)
    seq = kinds(frames)
    assert seq[0] == "ready" and frames[0]["resumed"] is False
    assert frames[0]["book"]["title"] == "Treasure Island"
    assert seq.index("chapter") < seq.index("line")
    assert next(f for f in frames if f["type"] == "chapter")["number"] == 1
    lines = [f for f in frames if f["type"] == "line"]
    assert [f["speaker"] for f in lines] == ["narrator", "Billy Bones"]
    assert seq.index("line") < seq.index("turn_lines")  # streamed ahead of the summary
    final = frames[-1]
    assert [line["id"] for line in final["lines"]] == ["narrator", "Billy Bones"]
    assert final["choices"] == ["Fetch the rum", "Ask about the chest", "Look outside"]
    assert conn.audio_chunks == 2
    assert [v for v, _ in voice.spoken] == ["bm_george", "am_onyx"]
    assert "session_id" not in final and "timing" not in seq  # timing comes after the turn


def test_typed_turn_and_control_frames(client, llm):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        start(conn)
        conn.send(type="text", text="look around")
        frames = conn.turn()
        assert "thinking" in kinds(frames)
        assert next(f for f in frames if f["type"] == "transcript")["text"] == "look around"

        conn.send(type="hint")
        hint = conn.turn()[-1]
        assert hint["lines"][0]["id"] == "narrator"
        assert "Ask for another hint" in hint["lines"][0]["text"]

        conn.send(type="repeat")
        repeat = conn.turn()[-1]
        assert [line["id"] for line in repeat["lines"]] == ["narrator", "Billy Bones"]

        conn.send(type="undo")
        undo = conn.turn()[-1]
        assert undo["lines"][0]["text"].startswith("We go back a step")


def test_chapter_card_when_story_crosses_a_chapter(client, llm):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        start(conn)
        for _ in range(5):
            llm.gm_queue.append(gm(("narrator", "Time passes."), advance_story=True))
            conn.send(type="continue")
            frames = conn.turn()
    chapter = [f for f in frames if f["type"] == "chapter"]
    assert chapter and chapter[0]["number"] == 2
    situation = [f for f in frames if f["type"] == "situation"][-1]
    assert situation["chapter"] == 2


def test_resume_replays_last_turn_without_a_new_llm_call(client, llm, store):
    with client.websocket_connect("/ws") as ws:
        first = start(Conn(ws))
    session_id = first[0]["session_id"]
    assert session_id in store.sessions
    calls = len(llm.calls)

    with client.websocket_connect("/ws") as ws:
        frames = start(Conn(ws), session_id=session_id)
    assert frames[0]["resumed"] is True and frames[0]["session_id"] == session_id
    assert frames[-1]["replay"] is True
    assert frames[-1]["choices"] == ["Fetch the rum", "Ask about the chest", "Look outside"]
    assert len(llm.calls) == calls


def test_new_flag_starts_over(client, store):
    with client.websocket_connect("/ws") as ws:
        first = start(Conn(ws))
    with client.websocket_connect("/ws") as ws:
        again = start(Conn(ws), session_id=first[0]["session_id"], new=True)
    assert again[0]["resumed"] is False
    assert again[0]["session_id"] != first[0]["session_id"]


def test_llm_failure_sends_retryable_error_and_retry_recovers(client, llm, store):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        ready = start(conn)[0]
        saved = store.sessions[ready["session_id"]]
        llm.fail = RuntimeError("provider down")
        conn.send(type="text", text="look around")
        error = conn.turn()[-1]
        assert error == {
            "type": "error",
            "code": "llm",
            "message": "The narrator lost the thread. Try again.",
            "retryable": True,
        }
        assert store.sessions[ready["session_id"]] == saved
        llm.fail = None
        conn.send(type="retry")
        frames = conn.turn()
        assert frames[-1]["type"] == "turn_lines"
        assert next(f for f in frames if f["type"] == "transcript")["text"] == "look around"


def test_malformed_frames_are_rejected_without_closing(client):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        ws.send_text("not json")
        assert conn.until("error")[-1]["code"] == "bad_frame"
        ws.send_text("[1, 2]")
        assert conn.until("error")[-1]["code"] == "bad_frame"
        conn.send(type="text", text="hello")
        assert conn.until("error")[-1]["code"] == "not_started"
        start(conn)
        conn.send(type="text", text="x" * (server.MAX_INPUT_CHARS + 1))
        assert conn.until("error")[-1]["code"] == "too_long"
        conn.send(type="text", text=42)
        assert conn.until("error")[-1]["code"] == "bad_frame"
        conn.send(type="dance")
        assert conn.until("error")[-1]["code"] == "bad_frame"
        conn.send(type="text", text="still here?")
        assert conn.turn()[-1]["type"] == "turn_lines"


def test_unknown_book(client):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        conn.send(type="start", book="moby-dick")
        assert conn.until("error")[-1]["code"] == "unknown_book"


def test_tts_failure_falls_back_to_text(client, voice):
    voice.tts_fail = True
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        conn.send(type="start", book="treasure-island")
        frames = conn.until("turn_lines")
    errors = [f for f in frames if f["type"] == "error"]
    assert [e["code"] for e in errors] == ["tts"] and errors[0]["retryable"] is False
    assert len(frames[-1]["lines"]) == 2


def test_text_only_mode_sends_no_audio(client, voice):
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        start(conn, voice=False)
        assert conn.audio_chunks == 0 and voice.spoken == []


def test_spoken_input_runs_a_turn(client, llm, voice):
    voice.heard = "hide behind the barrels"
    llm.intents["hide behind the barrels"] = Intent(type="hide", target="barrels")
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        start(conn)
        conn.send(type="mic", on=True)
        assert conn.until("mic")[-1]["on"] is True
        ws.send_bytes(np.zeros(1600, dtype=np.float32).tobytes())
        frames = conn.turn()
    assert "thinking" in kinds(frames)
    assert next(f for f in frames if f["type"] == "transcript")["text"] == voice.heard
    assert frames[-1]["type"] == "turn_lines"


def test_asr_failure_is_reported(client, voice):
    voice.asr_fail = True
    with client.websocket_connect("/ws") as ws:
        conn = Conn(ws)
        start(conn)
        conn.send(type="mic", on=True)
        conn.until("mic")
        ws.send_bytes(np.zeros(1600, dtype=np.float32).tobytes())
        error = conn.until("error")[-1]
    assert error["code"] == "asr" and error["retryable"] is True
