"""Text-to-speech via Kokoro (ONNX, fully local) with per-character voice casting.

Casting maps each compiled ``tts_profile`` sheet (e.g. "gravelly, slow, West
Country") onto a Kokoro voice preset + speed, deterministically, so a character
always speaks with the same voice across sessions. Narration and dialogue are
synthesized sentence-by-sentence so audio can start streaming before the whole
reply is rendered.
"""

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from talecraft.config import PROJECT_ROOT, settings
from talecraft.world.schema import WorldBible

MODELS_DIR = PROJECT_ROOT / "models"
KOKORO_FILES = {
    "kokoro-v1.0.onnx": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/kokoro-v1.0.onnx"
    ),
    "voices-v1.0.bin": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/voices-v1.0.bin"
    ),
}

TTS_SAMPLE_RATE = 24000

# British-English presets suit the launch title; distinct voices per register.
MALE_VOICES = ["bm_george", "bm_lewis", "bm_daniel", "bm_fable", "am_onyx", "am_fenrir"]
FEMALE_VOICES = ["bf_emma", "bf_isabella", "bf_alice", "bf_lily"]

FEMALE_HINTS = re.compile(
    r"\b(female|woman|girl|matron|lady|mother|mrs|miss)\b", re.IGNORECASE
)
SLOW_HINTS = re.compile(r"\b(slow|measured|deliberate|drawl|weary|old)\b", re.IGNORECASE)
FAST_HINTS = re.compile(r"\b(fast|quick|rapid|energetic|excit|nervous)\b", re.IGNORECASE)


def ensure_models() -> Path:
    """Download the Kokoro ONNX model + voice bank on first use (~340 MB)."""
    import httpx

    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in KOKORO_FILES.items():
        target = MODELS_DIR / name
        if target.exists():
            continue
        tmp = target.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=None) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in response.iter_bytes(1 << 20):
                    f.write(chunk)
        tmp.rename(target)
    return MODELS_DIR


@lru_cache
def _kokoro():
    from kokoro_onnx import Kokoro

    ensure_models()
    return Kokoro(str(MODELS_DIR / "kokoro-v1.0.onnx"), str(MODELS_DIR / "voices-v1.0.bin"))


@dataclass(frozen=True)
class VoicePreset:
    voice: str
    speed: float = 1.0


def cast_voices(bible: WorldBible) -> dict[str, VoicePreset]:
    """Assign a stable, distinct voice preset per major character."""
    presets: dict[str, VoicePreset] = {}
    male_i = female_i = 0
    for sheet in bible.voice_sheets:
        profile = f"{sheet.tts_profile} {sheet.persona}"
        if FEMALE_HINTS.search(profile):
            voice = FEMALE_VOICES[female_i % len(FEMALE_VOICES)]
            female_i += 1
        else:
            voice = MALE_VOICES[male_i % len(MALE_VOICES)]
            male_i += 1
        speed = 1.0
        if SLOW_HINTS.search(sheet.tts_profile):
            speed = 0.9
        elif FAST_HINTS.search(sheet.tts_profile):
            speed = 1.1
        presets[sheet.character] = VoicePreset(voice=voice, speed=speed)
    return presets


def preset_for(bible: WorldBible, speaker: str) -> VoicePreset:
    if speaker == "narrator":
        return VoicePreset(voice=settings().tts_voice_default, speed=1.0)
    presets = _cached_cast(bible.book)
    entry = bible.character_by_name(speaker)
    name = entry.canonical_name if entry else speaker
    return presets.get(name, VoicePreset(voice=settings().tts_voice_default, speed=1.0))


@lru_cache
def _cached_cast(book: str) -> dict[str, VoicePreset]:
    from talecraft.world.loader import load_world

    return cast_voices(load_world(book))


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text: str, max_chars: int = 300) -> list[str]:
    """Sentence chunks small enough for low-latency incremental synthesis."""
    parts: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > max_chars:
            cut = sentence.rfind(",", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            parts.append(sentence[:cut].strip())
            sentence = sentence[cut:].lstrip(", ")
        parts.append(sentence)
    return parts


@dataclass
class AudioChunk:
    pcm: np.ndarray  # float32 @ 24 kHz
    sample_rate: int
    text: str
    duration_ms: float  # synthesis wall time


def synthesize_stream(text: str, preset: VoicePreset) -> Iterator[AudioChunk]:
    """Yield one audio chunk per sentence, as soon as each is rendered."""
    kokoro = _kokoro()
    for sentence in split_sentences(text):
        t0 = time.perf_counter()
        samples, sample_rate = kokoro.create(
            sentence, voice=preset.voice, speed=preset.speed, lang="en-gb"
        )
        yield AudioChunk(
            pcm=samples.astype(np.float32, copy=False),
            sample_rate=sample_rate,
            text=sentence,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )


def warm_up() -> None:
    """Load the model and render a short phrase so first playback is fast."""
    for _ in synthesize_stream("Ready.", VoicePreset(voice=settings().tts_voice_default)):
        pass
