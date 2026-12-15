"""Device adapters: sounddevice (real hardware), file/array (offline input),
null/memory (tests, headless routing)."""
from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
import wave
from collections.abc import Iterator

import numpy as np

from openvox.audio.hal.devices import parse_device
from openvox.audio.resample import resample
from openvox.audio.types import AudioFormat, AudioFrame, to_mono_float32
from openvox.core.errors import AudioDeviceError

log = logging.getLogger(__name__)


_active_outputs = 0                 # open SoundDevicePlayback streams in this process
_active_lock = threading.Lock()


def refresh_portaudio() -> bool:
    """Re-scan audio devices (PortAudio caches the list at start-up, so a
    replugged or newly attached microphone is invisible until then).
    Only done while no OpenVox output stream is open; returns whether it ran."""
    with _active_lock:
        if _active_outputs:
            return False
        try:
            import sounddevice as sd
            sd._terminate()
            sd._initialize()
            return True
        except Exception as exc:
            log.debug("PortAudio refresh failed: %s", exc)
            return False


def _frame_len(fmt: AudioFormat, frame_ms: int) -> int:
    return max(1, int(fmt.sample_rate * frame_ms / 1000))


class _BaseCapture:
    id = "capture"

    def __init__(self) -> None:
        self._fmt: AudioFormat | None = None
        self._frame_len = 0
        self._closed = threading.Event()

    def open(self, fmt: AudioFormat, frame_ms: int) -> None:
        if fmt.channels != 1:
            raise AudioDeviceError("only mono capture is supported")
        self._fmt = fmt
        self._frame_len = _frame_len(fmt, frame_ms)
        self._closed.clear()

    def close(self) -> None:
        self._closed.set()

    def stats(self) -> dict:
        return {}

    def _require_open(self) -> AudioFormat:
        if self._fmt is None:
            raise AudioDeviceError(f"{self.id}: open() must be called before frames()")
        return self._fmt


# ---------------------------------------------------------------- sounddevice

class SoundDeviceCapture(_BaseCapture):
    """Microphone input through PortAudio (wraps the bounded-queue MicSource)."""

    def __init__(self, device: str | int | None = None, max_queue_s: float = 5.0) -> None:
        super().__init__()
        self._device = parse_device(device) if not isinstance(device, int) else device
        self._max_queue_s = max_queue_s
        self._mic = None
        self.id = f"sounddevice:{'default' if self._device is None else self._device}"

    def frames(self) -> Iterator[AudioFrame]:
        from openvox.stt.audio.sources import MicSource
        fmt = self._require_open()
        self._mic = MicSource(sample_rate=fmt.sample_rate,
                              frame_ms=int(round(1000 * self._frame_len / fmt.sample_rate)),
                              device=self._device, max_queue_s=self._max_queue_s)
        if self._closed.is_set():
            return
        dur = self._frame_len / fmt.sample_rate
        for index, samples in self._mic.indexed_frames():
            yield AudioFrame(samples, fmt, t_start=index * dur, seq=index, source_id=self.id)
            if self._closed.is_set():
                break

    def close(self) -> None:
        super().close()
        if self._mic is not None:
            self._mic.close()

    def reopen(self, fmt: AudioFormat, frame_ms: int) -> None:
        """After a device failure: re-scan devices (when safe), then open.
        Raises AudioDeviceError while no matching input device exists."""
        refresh_portaudio()
        try:
            import sounddevice as sd
            sd.check_input_settings(device=self._device, channels=1, samplerate=fmt.sample_rate,
                                    dtype="float32")
        except (ImportError, OSError) as exc:
            raise AudioDeviceError(str(exc)) from exc
        except Exception as exc:                 # PortAudioError / ValueError: not there yet
            raise AudioDeviceError(f"input device unavailable: {exc}") from exc
        self.open(fmt, frame_ms)

    def stats(self) -> dict:
        return self._mic.stats.as_dict() if self._mic is not None else {}


class SoundDevicePlayback:
    """Speaker output through PortAudio."""

    def __init__(self, device: str | int | None = None) -> None:
        self._device = parse_device(device) if not isinstance(device, int) else device
        self._stream = None
        self.id = f"sounddevice:{'default' if self._device is None else self._device}"
        self._lock = threading.Lock()

    def open(self, fmt: AudioFormat) -> None:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            raise AudioDeviceError('playback needs sounddevice: pip install "openvox[tts]"') from exc
        stream = sd.OutputStream(samplerate=fmt.sample_rate, channels=fmt.channels,
                                 dtype="float32", device=self._device)
        try:
            stream.start()
        except Exception as exc:
            with contextlib.suppress(Exception):
                stream.close()
            raise AudioDeviceError(str(exc)) from exc
        global _active_outputs
        with _active_lock:
            _active_outputs += 1
        self._stream = stream

    def write(self, samples: np.ndarray) -> None:
        stream = self._stream
        if stream is None:
            raise AudioDeviceError(f"{self.id}: not open")
        stream.write(np.ascontiguousarray(samples, dtype=np.float32))

    def latency(self) -> float:
        stream = self._stream
        lat = getattr(stream, "latency", 0.0) if stream is not None else 0.0
        return float(lat) if isinstance(lat, (int, float)) else 0.0

    def abort(self) -> None:
        stream = self._stream
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.abort()

    def close(self) -> None:
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            global _active_outputs
            with _active_lock:
                _active_outputs = max(0, _active_outputs - 1)
            with contextlib.suppress(Exception):
                stream.stop()
            with contextlib.suppress(Exception):
                stream.close()


# ---------------------------------------------------------------- file / array

def decode_file(path: str) -> tuple[np.ndarray, int]:
    """Decode an audio file to mono float32. Plain PCM WAV needs nothing extra;
    other formats (mp3, ogg, flac, m4a, ...) use PyAV when installed."""
    path = os.fspath(path)
    try:
        with wave.open(path, "rb") as w:
            width, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
            raw = w.readframes(w.getnframes())
        if width in (1, 2, 4):
            dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
            a = np.frombuffer(raw, dtype=dtype)
            if width == 1:
                a = (a.astype(np.float32) - 128.0) / 128.0
            a = a.reshape(-1, ch) if ch > 1 else a
            return to_mono_float32(a), sr
    except (wave.Error, EOFError):
        pass
    try:
        import av
    except ImportError as exc:
        raise AudioDeviceError(
            f"cannot decode {path!r}: not a 8/16/32-bit PCM WAV, and PyAV is not "
            'installed (pip install "openvox[stt-demo]")') from exc
    chunks, sr = [], None
    with av.open(path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono")
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                sr = rf.sample_rate
                chunks.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            if rf is not None:
                chunks.append(rf.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32), sr or 16000
    return np.concatenate(chunks).astype(np.float32), int(sr)


class ArrayCapture(_BaseCapture):
    """Frames from an in-memory mono array, resampled to the opened format."""

    def __init__(self, audio: np.ndarray, sample_rate: int, *, realtime: bool = False,
                 id: str = "array") -> None:
        super().__init__()
        self._audio = to_mono_float32(audio)
        self._sr = int(sample_rate)
        self._realtime = realtime
        self.id = id
        self._delivered = 0

    def frames(self) -> Iterator[AudioFrame]:
        fmt = self._require_open()
        audio = resample(self._audio, self._sr, fmt.sample_rate)
        n = self._frame_len
        for seq, start in enumerate(range(0, len(audio), n)):
            if self._closed.is_set():
                return
            chunk = audio[start:start + n]
            if len(chunk) < n:
                chunk = np.pad(chunk, (0, n - len(chunk)))
            if self._realtime:
                time.sleep(n / fmt.sample_rate)
            self._delivered += 1
            yield AudioFrame(chunk, fmt, t_start=start / fmt.sample_rate, seq=seq,
                             source_id=self.id)

    def stats(self) -> dict:
        return {"frames_captured": self._delivered}


class FileCapture(ArrayCapture):
    """Frames from an audio file (any rate/channels; see :func:`decode_file`)."""

    def __init__(self, path: str, *, realtime: bool = False) -> None:
        audio, sr = decode_file(path)
        super().__init__(audio, sr, realtime=realtime, id=f"file:{os.path.basename(path)}")


class NullCapture(_BaseCapture):
    """Endless silence (or ``duration_s`` of it), paced in real time by default."""

    id = "null"

    def __init__(self, duration_s: float | None = None, *, realtime: bool = True) -> None:
        super().__init__()
        self._duration = duration_s
        self._realtime = realtime

    def frames(self) -> Iterator[AudioFrame]:
        fmt = self._require_open()
        n = self._frame_len
        total = None if self._duration is None else int(self._duration * fmt.sample_rate / n)
        seq = 0
        silence = np.zeros(n, dtype=np.float32)
        while not self._closed.is_set() and (total is None or seq < total):
            if self._realtime:
                time.sleep(n / fmt.sample_rate)
            yield AudioFrame(silence, fmt, t_start=seq * n / fmt.sample_rate, seq=seq,
                             source_id=self.id)
            seq += 1


class MemoryPlayback:
    """A playback device that keeps what it was given (tests, file rendering)."""

    def __init__(self, *, realtime: bool = False, id: str = "memory") -> None:
        self.id = id
        self.fmt: AudioFormat | None = None
        self.chunks: list[np.ndarray] = []
        self.aborted = False
        self.closed = False
        self.opens = 0
        self._realtime = realtime

    def open(self, fmt: AudioFormat) -> None:
        self.fmt = fmt
        self.closed = False
        self.opens += 1

    def write(self, samples: np.ndarray) -> None:
        if self.fmt is None or self.closed:
            raise AudioDeviceError(f"{self.id}: not open")
        a = np.asarray(samples, dtype=np.float32).copy()
        self.chunks.append(a)
        if self._realtime:
            time.sleep(len(a) / self.fmt.sample_rate)

    def latency(self) -> float:
        return 0.0

    def abort(self) -> None:
        self.aborted = True

    def close(self) -> None:
        self.closed = True

    @property
    def audio(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype=np.float32)


def play_array(samples: np.ndarray, sample_rate: int, *,
               device: str | int | None = None,
               install_hint: str = 'Playback needs sounddevice: pip install "openvox[tts]".') -> None:
    """Blocking playback of a mono float32 array via sounddevice."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise AudioDeviceError(install_hint) from exc
    parsed = parse_device(device) if (device is not None and not isinstance(device, int)) else device
    try:
        sd.play(np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate), device=parsed)
        sd.wait()
    except sd.PortAudioError as exc:
        raise AudioDeviceError(str(exc)) from exc
