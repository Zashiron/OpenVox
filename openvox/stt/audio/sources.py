import logging
import queue
import threading
import time
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterator

import numpy as np

log = logging.getLogger(__name__)

def _iter_frames(audio: np.ndarray, frame_len: int, sample_rate: int,
                 realtime: bool) -> Iterator[np.ndarray]:
    """Yield fixed-size float32 frames from a mono audio array.

    The final short frame is zero-padded to ``frame_len``. When ``realtime``
    is set, sleeps one frame-duration between yields to simulate a live source.
    """
    for start in range(0, len(audio), frame_len):
        chunk = audio[start:start + frame_len]
        if len(chunk) < frame_len:
            chunk = np.pad(chunk, (0, frame_len - len(chunk)))
        if realtime:
            time.sleep(frame_len / sample_rate)
        yield chunk

class FrameSource(ABC):
    @abstractmethod
    def frames(self) -> Iterator[np.ndarray]:
        ...

    def close(self) -> None:
        pass

class FileSource(FrameSource):
    def __init__(self, path: str, frame_ms: int = 32,
                 sample_rate: int = 16000, realtime: bool = False) -> None:
        self._path = path
        self._frame_len = int(sample_rate * frame_ms / 1000)
        self._sample_rate = sample_rate
        self._realtime = realtime

    def frames(self) -> Iterator[np.ndarray]:
        with wave.open(self._path, "rb") as w:
            # Validate WAV format
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            framerate = w.getframerate()

            if channels != 1:
                raise ValueError(
                    f"FileSource expects {self._sample_rate} Hz mono 16-bit WAV; "
                    f"got {framerate} Hz, {channels} ch, {sampwidth} bytes/sample"
                )
            if sampwidth != 2:
                raise ValueError(
                    f"FileSource expects {self._sample_rate} Hz mono 16-bit WAV; "
                    f"got {framerate} Hz, {channels} ch, {sampwidth} bytes/sample"
                )
            if framerate != self._sample_rate:
                raise ValueError(
                    f"FileSource expects {self._sample_rate} Hz mono 16-bit WAV; "
                    f"got {framerate} Hz, {channels} ch, {sampwidth} bytes/sample"
                )

            raw = w.readframes(w.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        yield from _iter_frames(audio, self._frame_len, self._sample_rate,
                                self._realtime)

class ArraySource(FrameSource):
    """A frame source over an in-memory mono float32 array.

    Used to feed already-decoded/resampled audio (e.g. the demo's PyAV loader
    output) into the engine without going through a WAV file. The array is
    assumed to be mono, ``sample_rate`` Hz, float32 in [-1, 1].
    """

    def __init__(self, audio: np.ndarray, frame_ms: int = 32,
                 sample_rate: int = 16000, realtime: bool = False) -> None:
        self._audio = np.ascontiguousarray(audio, dtype=np.float32)
        self._frame_len = int(sample_rate * frame_ms / 1000)
        self._sample_rate = sample_rate
        self._realtime = realtime

    def frames(self) -> Iterator[np.ndarray]:
        yield from _iter_frames(self._audio, self._frame_len,
                                self._sample_rate, self._realtime)

class MicStats:
    """Counters describing microphone health; read them while streaming."""

    def __init__(self) -> None:
        self.frames_captured = 0
        self.frames_dropped = 0      # dropped because processing fell behind
        self.input_overflows = 0     # PortAudio reported lost input samples
        self.status_events = 0       # any non-empty PortAudio status flag
        self.max_queue_depth = 0

    def as_dict(self) -> dict:
        return dict(vars(self))


class MicSource(FrameSource):
    """Live microphone frames via sounddevice.

    The audio callback only copies into a *bounded* queue. If the consumer
    falls behind by more than ``max_queue_s`` the oldest frames are dropped
    (keeping latency bounded rather than letting memory grow without limit),
    and every drop / PortAudio status flag is counted in :attr:`stats`.
    """

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 32,
                 device: int | str | None = None, max_queue_s: float = 5.0) -> None:
        self._sample_rate = sample_rate
        self._frame_len = int(sample_rate * frame_ms / 1000)
        self._device = device
        self._stop = threading.Event()
        self._max_frames = max(1, int(round(max_queue_s * 1000 / frame_ms)))
        self.stats = MicStats()
        self._last_warn = 0.0

    def _warn(self, msg: str, *args) -> None:
        now = time.monotonic()
        if now - self._last_warn >= 5.0:      # rate-limit: callbacks run ~30x/s
            self._last_warn = now
            log.warning(msg, *args)

    def _enqueue(self, q: "queue.Queue", frame: np.ndarray, status=None) -> None:
        """Audio-callback body (kept separate so it can be unit-tested).

        Queue items are ``(capture_index, frame)``: the index counts every
        frame the device delivered, so consumers can see dropped frames as
        gaps and keep timestamps on the device clock."""
        st = self.stats
        if status:
            st.status_events += 1
            if getattr(status, "input_overflow", False):
                st.input_overflows += 1
            self._warn("Microphone status: %s (overflows so far: %d)", status, st.input_overflows)
        index = st.frames_captured
        st.frames_captured += 1
        while True:
            try:
                q.put_nowait((index, frame))
                break
            except queue.Full:
                try:
                    q.get_nowait()             # drop the oldest frame
                    st.frames_dropped += 1
                except queue.Empty:
                    pass
        depth = q.qsize()
        if depth > st.max_queue_depth:
            st.max_queue_depth = depth
        if st.frames_dropped and st.frames_dropped % 32 == 1:
            self._warn("STT is falling behind the microphone; dropped %d frame(s) so far.",
                       st.frames_dropped)

    def frames(self) -> Iterator[np.ndarray]:
        for _, frame in self.indexed_frames():
            yield frame

    def indexed_frames(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(capture_index, frame)``; gaps in the index are dropped frames."""
        import sounddevice as sd

        q: "queue.Queue" = queue.Queue(maxsize=self._max_frames)

        def callback(indata, frames, time_info, status):
            self._enqueue(q, indata[:, 0].copy(), status)

        try:
            with sd.InputStream(samplerate=self._sample_rate, channels=1,
                                dtype="float32", blocksize=self._frame_len,
                                device=self._device, callback=callback):
                while not self._stop.is_set():
                    try:
                        yield q.get(timeout=0.1)
                    except queue.Empty:
                        continue
        except sd.PortAudioError as exc:
            raise AudioDeviceError(str(exc)) from exc

    def close(self) -> None:
        self._stop.set()

from openvox.core.errors import AudioDeviceError  # noqa: E402  (re-exported)
