from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int
    channels: int = 1
    dtype: str = "float32"          # canonical internal type, range [-1, 1]

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.channels <= 0:
            raise ValueError("sample_rate and channels must be > 0")

    def duration(self, n_samples: int) -> float:
        return n_samples / self.sample_rate


@dataclass(frozen=True, eq=False)
class AudioFrame:
    """A capture-side block of audio, stamped on the source's clock."""
    samples: np.ndarray              # (n,) mono, or (n, channels)
    fmt: AudioFormat
    t_start: float                   # seconds since the source opened
    seq: int                         # increasing; a gap means frames were dropped
    source_id: str = ""

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration(self) -> float:
        return self.fmt.duration(self.n_samples)

    @property
    def t_end(self) -> float:
        return self.t_start + self.duration


@dataclass(frozen=True, eq=False)
class AudioChunk:
    """A synthesis-side block of audio (variable length)."""
    samples: np.ndarray
    fmt: AudioFormat
    text: str | None = None          # the segment this audio speaks
    is_last: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.fmt.duration(int(self.samples.shape[0]))

    @classmethod
    def from_result(cls, result, text: str | None = None) -> "AudioChunk":
        """Wrap a TTSResult-like object (``.audio``, ``.sample_rate``)."""
        return cls(np.asarray(result.audio, dtype=np.float32),
                   AudioFormat(int(result.sample_rate)), text=text)


def to_mono_float32(samples: np.ndarray) -> np.ndarray:
    a = np.asarray(samples)
    if a.dtype.kind in "iu":
        scale = float(np.iinfo(a.dtype).max) + 1.0
        a = a.astype(np.float32) / scale
    a = a.astype(np.float32, copy=False)
    if a.ndim == 2:
        a = a.mean(axis=1, dtype=np.float32)
    elif a.ndim != 1:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {a.shape}")
    return a
