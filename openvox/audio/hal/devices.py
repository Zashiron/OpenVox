from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from openvox.audio.types import AudioFormat, AudioFrame


@dataclass(frozen=True)
class DeviceInfo:
    id: str
    name: str
    host_api: str = ""
    max_input_channels: int = 0
    max_output_channels: int = 0
    default_sample_rate: float = 0.0
    is_default_input: bool = False
    is_default_output: bool = False


@runtime_checkable
class CaptureDevice(Protocol):
    """A source of fixed-size, timestamped frames."""
    id: str

    def open(self, fmt: AudioFormat, frame_ms: int) -> None: ...
    def frames(self) -> Iterator[AudioFrame]: ...   # ends when closed or exhausted
    def close(self) -> None: ...
    def stats(self) -> dict: ...


@runtime_checkable
class PlaybackDevice(Protocol):
    """A sink that plays mono float32 audio at the format it was opened with."""
    id: str

    def open(self, fmt: AudioFormat) -> None: ...
    def write(self, samples: np.ndarray) -> None: ...   # blocks while the device buffer is full
    def latency(self) -> float: ...                     # seconds of audio buffered in the device
    def abort(self) -> None: ...                        # discard buffered audio now
    def close(self) -> None: ...


def list_devices() -> list[DeviceInfo]:
    """Audio devices visible to PortAudio (empty if sounddevice is missing)."""
    try:
        import sounddevice as sd
    except (ImportError, OSError):
        return []
    try:
        devices = sd.query_devices()
        apis = sd.query_hostapis()
        default_in, default_out = sd.default.device
    except Exception:
        return []
    out = []
    for i, d in enumerate(devices):
        api = apis[d["hostapi"]]["name"] if d.get("hostapi") is not None else ""
        out.append(DeviceInfo(
            id=str(i), name=d["name"], host_api=api,
            max_input_channels=int(d["max_input_channels"]),
            max_output_channels=int(d["max_output_channels"]),
            default_sample_rate=float(d["default_samplerate"]),
            is_default_input=(i == default_in), is_default_output=(i == default_out)))
    return out


def parse_device(spec: str | None) -> int | str | None:
    """Config device spec -> sounddevice argument (index, name substring, default)."""
    if spec is None or str(spec).strip().lower() in ("", "default"):
        return None
    spec = str(spec).strip()
    return int(spec) if spec.isdigit() else spec
