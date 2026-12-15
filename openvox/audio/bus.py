"""Capture bus: one capture device, many independent readers.

A pump thread reads frames from the device into a bounded ring buffer.
Each :class:`BusReader` has its own cursor, so the STT listener and the
barge-in detector (and a recorder, an IPC stream, ...) all see the same
audio from one open device. A reader that falls more than ``reader_lag_s``
behind skips forward to the newest audio and the gap is counted, mirroring
the drop-oldest behaviour of the original single-consumer microphone queue.

A reader can be opened ``from_now`` (default; only audio captured after it
opened) or with ``history_s`` of already-captured audio, which lets a
listener include speech that started a moment before it attached.

``processor`` (e.g. the duplex coordinator's echo canceller) runs on every
frame in the capture thread before readers see it. With ``reconnect`` (the
runtime's default), a failing device - an unplugged USB microphone - is
reopened with backoff instead of ending the stream: readers simply see a gap,
and ``CaptureLost`` / ``CaptureRecovered`` events report it.
"""
from __future__ import annotations

import collections
import contextlib
import itertools
import logging
import threading
import time
from collections.abc import Iterator

import numpy as np

from openvox.audio.hal.devices import CaptureDevice
from openvox.audio.resample import StreamResampler
from openvox.audio.types import AudioFormat, AudioFrame
from openvox.core.errors import AudioDeviceError
from openvox.core.events import (CaptureClosed, CaptureGap, CaptureLost, CaptureOpened,
                                 CaptureRecovered, EventBus, NullBus)

log = logging.getLogger(__name__)
_reader_ids = itertools.count(1)


class CaptureBus:
    def __init__(self, device: CaptureDevice, fmt: AudioFormat, *, frame_ms: int = 32,
                 buffer_s: float = 10.0, reader_lag_s: float = 5.0,
                 events: EventBus | None = None, session_id: str | None = None,
                 processor=None, reconnect: bool = False,
                 reconnect_backoff: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)) -> None:
        self.device = device
        self.fmt = fmt
        self.frame_ms = frame_ms
        frame_s = frame_ms / 1000.0
        self._capacity = max(2, int(round(buffer_s / frame_s)))
        self._max_lag = max(1, min(self._capacity, int(round(reader_lag_s / frame_s))))
        self._frames: collections.deque[AudioFrame] = collections.deque(maxlen=self._capacity)
        self._first_index = 0          # bus index of self._frames[0]
        self._next_index = 0           # bus index the next frame will get
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._running = False
        self._ended = False
        self._error: BaseException | None = None
        self._readers: set["BusReader"] = set()
        self._events = events or NullBus()
        self._session_id = session_id
        self._processor = processor
        self._reconnect = reconnect
        self._backoff = reconnect_backoff
        self._stop_evt = threading.Event()
        self.opens = 0
        self.reconnects = 0
        self.processor_errors = 0

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "CaptureBus":
        with self._cond:
            if self._running:
                return self
            self._running = True
            self._ended = False
            self._error = None
        self._stop_evt.clear()
        try:
            self.device.open(self.fmt, self.frame_ms)
        except Exception:
            with self._cond:
                self._running = False
            raise
        self.opens += 1
        self._thread = threading.Thread(target=self._pump, daemon=True, name="openvox-capture")
        self._thread.start()
        self._events.publish(CaptureOpened(device=self.device.id, sample_rate=self.fmt.sample_rate,
                                           session_id=self._session_id))
        return self

    def stop(self, timeout: float = 2.0) -> None:
        with self._cond:
            was_running = self._running
            self._running = False
            self._cond.notify_all()
        self._stop_evt.set()
        with contextlib.suppress(Exception):
            self.device.close()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
            if t.is_alive():
                log.warning("capture pump thread did not exit within %.1fs", timeout)
        if was_running:
            self._events.publish(CaptureClosed(device=self.device.id, reason="stopped",
                                               session_id=self._session_id))

    def __enter__(self) -> "CaptureBus":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def running(self) -> bool:
        return self._running and not self._ended

    @property
    def error(self) -> BaseException | None:
        return self._error

    def stats(self) -> dict:
        with self._cond:
            readers = {r.name: {"lag_frames": self._next_index - r._cursor,
                                "skipped_frames": r.skipped_frames} for r in self._readers}
            buffered = len(self._frames)
        return {"device": self.device.id, "frames": self._next_index, "buffered": buffered,
                "readers": readers, "reconnects": self.reconnects,
                "processor_errors": self.processor_errors, "device_stats": self.device.stats()}

    def _pump(self) -> None:
        reason = "ended"
        try:
            while True:
                failure = None
                try:
                    for frame in self.device.frames():
                        if self._processor is not None:
                            frame = self._process(frame)
                        with self._cond:
                            if not self._running:
                                reason = "stopped"
                                return
                            if len(self._frames) == self._capacity:
                                self._first_index += 1
                            self._frames.append(frame)
                            self._next_index += 1
                            self._cond.notify_all()
                except Exception as exc:
                    failure = exc
                if not self._running:
                    reason = "stopped"
                    return
                if failure is None:
                    return                         # the source ended normally (file, array)
                if not self._reconnect or not self._recover(failure):
                    self._error = failure
                    reason = f"error: {failure}"
                    log.error("capture device %s failed: %s", self.device.id, failure)
                    return
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()
            if reason != "stopped" and self._running:
                self._events.publish(CaptureClosed(device=self.device.id, reason=reason,
                                                   session_id=self._session_id))

    def _process(self, frame: AudioFrame) -> AudioFrame:
        try:
            return self._processor(frame)
        except Exception as exc:                   # audio keeps flowing, unprocessed
            self.processor_errors += 1
            if self.processor_errors in (1, 10, 100) or self.processor_errors % 1000 == 0:
                log.error("capture processor failed (%d times): %s", self.processor_errors, exc)
            return frame

    def _recover(self, failure: BaseException) -> bool:
        """Reopen the device after a failure. True once it is open again,
        False if the bus was stopped meanwhile."""
        log.warning("capture device %s lost (%s); reopening", self.device.id, failure)
        self._events.publish(CaptureLost(device=self.device.id, error=str(failure),
                                         session_id=self._session_id))
        t0 = time.monotonic()
        attempt = 0
        with contextlib.suppress(Exception):
            self.device.close()
        while self._running:
            delay = self._backoff[min(attempt, len(self._backoff) - 1)]
            if self._stop_evt.wait(delay):
                return False
            attempt += 1
            try:
                reopen = getattr(self.device, "reopen", None)
                if reopen is not None:
                    reopen(self.fmt, self.frame_ms)
                else:
                    self.device.open(self.fmt, self.frame_ms)
            except Exception as exc:
                if attempt in (1, 5) or attempt % 20 == 0:
                    log.info("reopening %s failed (attempt %d): %s", self.device.id, attempt, exc)
                continue
            self.reconnects += 1
            after = time.monotonic() - t0
            log.warning("capture device %s recovered after %.1fs", self.device.id, after)
            self._events.publish(CaptureRecovered(device=self.device.id, after_s=round(after, 2),
                                                  attempts=attempt, session_id=self._session_id))
            return True
        return False

    # ------------------------------------------------------------ readers

    def reader(self, name: str | None = None, *, sample_rate: int | None = None,
               history_s: float = 0.0) -> "BusReader":
        """Attach a reader. ``sample_rate`` resamples for this reader only."""
        if not self._running:
            raise AudioDeviceError("capture bus is not running; call start() first")
        r = BusReader(self, name or f"reader{next(_reader_ids)}", sample_rate)
        with self._cond:
            back = int(round(history_s * 1000 / self.frame_ms))
            r._cursor = max(self._first_index, self._next_index - back)
            self._readers.add(r)
        return r

    def _detach(self, r: "BusReader") -> None:
        with self._cond:
            self._readers.discard(r)
            self._cond.notify_all()

    def _next(self, r: "BusReader", timeout: float | None) -> AudioFrame | None:
        """Next frame for reader ``r``; None when closed/ended or on timeout."""
        with self._cond:
            while True:
                if r._closed:
                    return None
                if r._cursor < self._first_index:            # overwritten by the ring
                    self._skip(r, self._first_index - r._cursor)
                lag = self._next_index - r._cursor
                if lag > self._max_lag:
                    self._skip(r, lag - self._max_lag)
                if r._cursor < self._next_index:
                    frame = self._frames[r._cursor - self._first_index]
                    r._cursor += 1
                    return frame
                if self._ended or not self._running:
                    if self._error is not None and not r._error_raised:
                        r._error_raised = True
                        raise AudioDeviceError(f"capture device failed: {self._error}") \
                            from self._error
                    return None
                if not self._cond.wait(timeout):
                    return None

    def _skip(self, r: "BusReader", n: int) -> None:
        r._cursor += n
        r.skipped_frames += n
        self._events.publish(CaptureGap(reader=r.name, frames=n, session_id=self._session_id))


class BusReader:
    """An independent cursor on a :class:`CaptureBus`.

    Iterating yields :class:`AudioFrame` objects; :meth:`arrays` yields bare
    numpy arrays, which is what the STT transcriber consumes. Closing a reader
    (or the bus stopping) ends the iteration.
    """

    def __init__(self, bus: CaptureBus, name: str, sample_rate: int | None) -> None:
        self.bus = bus
        self.name = name
        self.skipped_frames = 0
        self._cursor = 0
        self._closed = False
        self._error_raised = False
        src = bus.fmt.sample_rate
        self.sample_rate = sample_rate or src
        self._resampler = StreamResampler(src, self.sample_rate) if self.sample_rate != src else None
        # resampled output is re-chunked to fixed frames (VADs need a fixed size)
        self._frame_len = max(1, int(round(self.sample_rate * bus.frame_ms / 1000)))
        self._pending = np.zeros(0, dtype=np.float32)
        self._out_seq = 0
        self._flushed = False
        self._out_pos = 0              # samples emitted at the output rate

    def read(self, timeout: float | None = None) -> AudioFrame | None:
        """Next frame (at this reader's rate), or None when the stream ended,
        the reader was closed, or ``timeout`` elapsed."""
        if self._resampler is None:
            return self.bus._next(self, timeout)
        fmt = AudioFormat(self.sample_rate)
        while len(self._pending) < self._frame_len:
            frame = self.bus._next(self, timeout)
            if frame is None:
                if self._closed or not self.bus._ended or self._flushed:
                    return None                    # closed, or just a timeout
                # stream ended: emit the resampler's tail as a last, padded frame
                self._flushed = True
                tail = np.concatenate([self._pending, self._resampler.flush()])
                if not len(tail):
                    return None
                self._pending = np.pad(tail, (0, (-len(tail)) % self._frame_len))
                break
            self._pending = np.concatenate([self._pending, self._resampler.process(frame.samples)])
        out, self._pending = self._pending[:self._frame_len], self._pending[self._frame_len:]
        result = AudioFrame(out, fmt, t_start=self._out_pos / self.sample_rate,
                            seq=self._out_seq, source_id=self.bus.device.id)
        self._out_seq += 1
        self._out_pos += len(out)
        return result

    def __iter__(self) -> Iterator[AudioFrame]:
        while True:
            frame = self.read(timeout=None)
            if frame is None:
                return
            yield frame

    def arrays(self) -> Iterator[np.ndarray]:
        for frame in self:
            if len(frame.samples):
                yield frame.samples

    def close(self) -> None:
        self._closed = True
        self.bus._detach(self)

    def __enter__(self) -> "BusReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ReaderSource:
    """Adapts a :class:`BusReader` to the STT ``FrameSource`` interface."""

    def __init__(self, reader: BusReader) -> None:
        self.reader = reader

    @property
    def sample_rate(self) -> int:
        return self.reader.sample_rate

    def frames(self) -> Iterator[np.ndarray]:
        return self.reader.arrays()

    def close(self) -> None:
        self.reader.close()
