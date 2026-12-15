from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
import wave

import numpy as np

from openvox.core.errors import AudioDeviceError  # noqa: F401  (re-exported)


LIMIT_KNEE = 0.9
LIMIT_CEILING = 0.99


def soft_limit(audio: np.ndarray, knee: float = LIMIT_KNEE, ceiling: float = LIMIT_CEILING) -> np.ndarray:
    """Keep peaks below full scale without changing anything quieter.

    Samples under ``knee`` pass untouched; above it a tanh curve bends them
    smoothly toward ``ceiling`` (never reached), so nothing clips on the way
    to 16-bit output and no gain changes between streamed chunks."""
    a = np.asarray(audio, dtype=np.float32)
    mag = np.abs(a)
    over = mag > knee
    if not over.any():
        return a
    out = a.copy()
    room = ceiling - knee
    out[over] = np.sign(a[over]) * (knee + room * np.tanh((mag[over] - knee) / room))
    return out


def normalize_loudness(audio: np.ndarray, target_dbfs: float = -20.0,
                       peak_limit: float = 0.98) -> np.ndarray:
    """Scale mono float32 audio toward ``target_dbfs`` RMS without clipping."""
    a = np.asarray(audio, dtype=np.float32)
    if a.size == 0:
        return a
    rms = float(np.sqrt(np.mean(a * a)))
    if rms < 1e-6:
        return a
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = min(target_rms / rms, 10.0)
    scaled = a * gain
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return np.ascontiguousarray(scaled, dtype=np.float32)


@dataclass(eq=False)
class TTSResult:
    audio: np.ndarray          # mono float32 in [-1, 1]
    sample_rate: int

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0

    def save_wav(self, path: str) -> None:
        # Scale-then-clip so a +1.0 sample maps to 32767, not a wrapped -32768.
        pcm = np.clip(np.asarray(self.audio, dtype=np.float32) * 32768.0,
                      -32768, 32767).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm.tobytes())


class TTSBackend(ABC):
    def capabilities(self) -> dict[str, Any]:
        """Declare supported languages, streaming granularity, and controls."""
        return {
            "languages": ["en-us"],
            "sample_rate": 24000,
            "streaming": "segment",
            "speed_range": (0.25, 4.0),
            "ssml_subset": ["break", "prosody", "say-as"],
        }

    @abstractmethod
    def synthesize(self, text: str, voice: str, speed: float) -> TTSResult:
        """Synthesize speech for text with the given voice and speed."""
        raise NotImplementedError

    def stream_segments(self, segments: list[str], voice: str,
                        speed: float) -> Iterator[TTSResult]:
        """Yield one synthesized chunk per segment, in order.

        Default implementation loops synthesize(); backends may override for
        finer-grained streaming."""
        for seg in segments:
            yield self.synthesize(seg, voice, speed)
