"""Streaming voice-activity detection (Silero VAD).

Feed arbitrary-size chunks of 16 kHz float32 mono PCM; complete utterances
(numpy arrays) come back once the speaker pauses. Silero processes fixed
512-sample windows, so this class handles buffering and utterance assembly.
"""

from dataclasses import dataclass, field

import numpy as np

WINDOW = 512  # samples per Silero window @ 16 kHz
SAMPLE_RATE = 16000
PRE_ROLL_MS = 200  # audio kept before detected speech start
MIN_UTTERANCE_MS = 250  # discard blips shorter than this


def _load_iterator():
    from silero_vad import VADIterator, load_silero_vad

    model = load_silero_vad()
    return VADIterator(
        model,
        threshold=0.5,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=600,
        speech_pad_ms=100,
    )


@dataclass
class UtteranceDetector:
    _iterator: object = field(default_factory=_load_iterator)
    _pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    _audio: list[np.ndarray] = field(default_factory=list)
    _consumed: int = 0  # total samples fed to the VAD so far
    _speech_start: int | None = None

    @property
    def in_speech(self) -> bool:
        return self._speech_start is not None

    def feed(self, pcm: np.ndarray) -> list[np.ndarray]:
        """Consume a mic chunk; return zero or more finished utterances."""
        self._audio.append(pcm.astype(np.float32, copy=False))
        self._pending = np.concatenate([self._pending, pcm.astype(np.float32, copy=False)])

        utterances: list[np.ndarray] = []
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            event = self._iterator(window)
            self._consumed += WINDOW
            if not event:
                continue
            if "start" in event:
                self._speech_start = int(event["start"])
            elif "end" in event and self._speech_start is not None:
                utterance = self._slice(self._speech_start, int(event["end"]))
                self._speech_start = None
                if len(utterance) >= MIN_UTTERANCE_MS * SAMPLE_RATE // 1000:
                    utterances.append(utterance)
        self._trim()
        return utterances

    def _slice(self, start: int, end: int) -> np.ndarray:
        audio = np.concatenate(self._audio) if self._audio else np.zeros(0, dtype=np.float32)
        base = self._consumed - len(audio) + len(self._pending)
        pre_roll = PRE_ROLL_MS * SAMPLE_RATE // 1000
        lo = max(0, start - base - pre_roll)
        hi = max(lo, min(len(audio), end - base))
        return audio[lo:hi]

    def _trim(self) -> None:
        """Bound memory: outside speech, keep only a few seconds of history."""
        if self.in_speech:
            return
        keep = SAMPLE_RATE * 5
        audio = np.concatenate(self._audio) if self._audio else np.zeros(0, dtype=np.float32)
        if len(audio) > keep:
            self._audio = [audio[-keep:]]
        elif self._audio:
            self._audio = [audio]

    def reset(self) -> None:
        self._iterator.reset_states()
        self._pending = np.zeros(0, dtype=np.float32)
        self._audio = []
        self._consumed = 0
        self._speech_start = None
