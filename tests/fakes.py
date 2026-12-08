"""Fake LLM, retrieval, session store, ASR and TTS for tests. Nothing here touches a network,
a model or a database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from talecraft.engine.state import CastResponse, GameState, GMResponse, Intent
from talecraft.llm.client import Usage
from talecraft.retrieval.retriever import ScopedContext


def gm(*lines: tuple[str, str], **kw: Any) -> GMResponse:
    return GMResponse(
        lines=[{"speaker": s, "text": t} for s, t in lines],
        location=kw.pop("location", "the Admiral Benbow inn"),
        **kw,
    )


@dataclass
class FakeLLM:
    """Scripted structured responses. ``gm_queue`` / ``cast_queue`` are consumed in order;
    when empty a default reply is used. ``fail`` makes every call raise."""

    gm_queue: list[GMResponse] = field(default_factory=list)
    cast_queue: list[CastResponse] = field(default_factory=list)
    intents: dict[str, Intent] = field(default_factory=dict)
    fail: Exception | None = None
    chunk: int = 9
    calls: list[str] = field(default_factory=list)

    def _respond(self, output_format: type, user: str):
        if self.fail is not None:
            raise self.fail
        name = output_format.__name__
        self.calls.append(name)
        if output_format is GMResponse:
            if self.gm_queue:
                return self.gm_queue.pop(0)
            return gm(
                ("narrator", "Rain lashes the windows of the inn."),
                ("Billy Bones", "Fetch me rum, boy!"),
                suggested_actions=["Fetch the rum", "Ask about the chest", "Look outside"],
            )
        if output_format is CastResponse:
            if self.cast_queue:
                return self.cast_queue.pop(0)
            return CastResponse(reply="Mind your own business, matey.", suggested_actions=["Leave"])
        if output_format is Intent:
            said = user.rsplit("Player input: ", 1)[-1].strip()
            return self.intents.get(said, Intent(type="examine"))
        return output_format.model_validate({"summary": "So far, so good."})

    def parse_structured(self, output_format, *, user, system=None, **_):
        return self._respond(output_format, user), Usage(model="fake", provider="fake")

    def stream_structured(self, output_format, *, user, system=None, on_text, **_):
        result = self._respond(output_format, user)
        text = result.model_dump_json()
        for end in range(self.chunk, len(text) + self.chunk, self.chunk):
            on_text(text[:end])
        return result, Usage(model="fake", provider="fake")


def install_fake_llm(monkeypatch, llm: FakeLLM | None = None) -> FakeLLM:
    from talecraft.engine import graph
    from talecraft.llm import client

    llm = llm or FakeLLM()
    monkeypatch.setattr(graph, "parse_structured", llm.parse_structured)
    monkeypatch.setattr(graph, "stream_structured", llm.stream_structured)
    monkeypatch.setattr(client, "parse_structured", llm.parse_structured)
    empty = ScopedContext(hits=[])
    monkeypatch.setattr(graph, "retrieve_for_narrator", lambda *a, **k: empty)
    monkeypatch.setattr(graph, "retrieve_for_character", lambda *a, **k: empty)
    return llm


class MemoryStore:
    def __init__(self) -> None:
        self.sessions: dict[str, str] = {}

    def save(self, game: GameState) -> None:
        self.sessions[game.session_id] = game.model_dump_json()

    def load(self, session_id: str) -> GameState | None:
        raw = self.sessions.get(session_id)
        return GameState.model_validate_json(raw) if raw else None


@dataclass
class FakeTranscript:
    text: str
    duration_ms: float = 5.0


@dataclass
class FakeChunk:
    pcm: np.ndarray
    sample_rate: int = 24000
    text: str = ""
    duration_ms: float = 1.0


class FakeVoice:
    """Stands in for asr, tts and the VAD utterance detector."""

    def __init__(self) -> None:
        self.heard = "look around"
        self.spoken: list[tuple[str, str]] = []
        self.tts_fail = False
        self.asr_fail = False

    def transcribe(self, audio) -> FakeTranscript:
        if self.asr_fail:
            raise RuntimeError("asr exploded")
        return FakeTranscript(self.heard)

    def synthesize_stream(self, text: str, preset):
        if self.tts_fail:
            raise RuntimeError("tts exploded")
        self.spoken.append((preset.voice, text))
        yield FakeChunk(pcm=np.zeros(240, dtype=np.float32), text=text)


class FakeDetector:
    """Every audio frame is one complete utterance."""

    def feed(self, pcm) -> list:
        return [pcm]


