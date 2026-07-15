"""Speech-to-text via faster-whisper (distil-whisper, int8, fully local)."""

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from talecraft.config import settings


@dataclass
class Transcript:
    text: str
    duration_ms: float
    audio_seconds: float


@lru_cache
def _model():
    from faster_whisper import WhisperModel

    cfg = settings()
    return WhisperModel(cfg.whisper_model, device="cpu", compute_type=cfg.whisper_compute_type)


def warm_up() -> None:
    """Load weights and run a tiny inference so the first real turn is fast."""
    transcribe(np.zeros(16000, dtype=np.float32))


def transcribe(pcm: np.ndarray) -> Transcript:
    """Transcribe 16 kHz float32 mono PCM."""
    t0 = time.perf_counter()
    segments, info = _model().transcribe(
        pcm,
        language="en",
        beam_size=1,
        vad_filter=False,  # VAD already ran upstream
        condition_on_previous_text=False,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return Transcript(
        text=text,
        duration_ms=(time.perf_counter() - t0) * 1000,
        audio_seconds=len(pcm) / 16000,
    )
