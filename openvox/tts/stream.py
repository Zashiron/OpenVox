import contextlib
import enum
import logging
import queue
import threading

import numpy as np

from openvox.audio.resample import resample
from openvox.audio.types import AudioFormat

log = logging.getLogger(__name__)


class PlaybackState(enum.Enum):
    """Lifecycle of a playback session (see the 2.0 spec, section 7.5)::

        CREATED -> PLAYING -> DRAINING -> COMPLETED
           |          |          |
           +----------+----------+--> STOPPING -> CANCELLED
        any state --(error)--> FAILED
    """
    CREATED = "created"
    PLAYING = "playing"        # synthesizing and playing
    DRAINING = "draining"      # synthesis finished, buffered audio still playing
    COMPLETED = "completed"
    STOPPING = "stopping"      # stop() called, worker or device not yet released
    CANCELLED = "cancelled"
    FAILED = "failed"

    @property
    def terminal(self) -> bool:
        return self in (PlaybackState.COMPLETED, PlaybackState.CANCELLED, PlaybackState.FAILED)


class _SegmentRecorder:
    """Iterate text segments, remembering the most recently pulled one.

    With the default ``stream_segments`` (one chunk per segment, pulled
    lazily), the text of the segment just pulled is the text of the chunk the
    backend yields next, which lets playback report what was actually heard.
    """

    def __init__(self, segments) -> None:
        self._it = iter(segments)
        self.current: str | None = None

    def __iter__(self):
        for seg in self._it:
            self.current = seg
            yield seg

    def close(self) -> None:
        close = getattr(self._it, "close", None)
        if close is not None:
            close()


class SpeechHandle:
    """Controls a streaming synthesis+playback session.

    ``stop()`` is the barge-in primitive: it cuts audio immediately and is
    safe to call from any thread. ``done`` only becomes true once the
    synthesis worker has actually exited *and* playback has finished or been
    aborted, so it reliably means "no resources are still in use".
    """

    def __init__(self, player, *, events=None, session_id: str | None = None,
                 on_state=None) -> None:
        self._player = player
        self._events = events
        self._session_id = session_id
        self._on_state = on_state
        self._reported = PlaybackState.CREATED
        self._report_lock = threading.Lock()
        if hasattr(player, "on_idle"):
            player.on_idle = self._notify
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread = None
        self._error = None
        self._played: list[str] = []
        self._played_lock = threading.Lock()

    def start(self, backend, voice_id: str, speed: float, segments) -> None:
        self._player.start()
        self._report(PlaybackState.PLAYING)
        self._thread = threading.Thread(
            target=self._produce, args=(backend, voice_id, speed, segments),
            daemon=True, name="openvox-tts-producer")
        self._thread.start()

    def _mark_played(self, text: str | None) -> None:
        if not text:
            return
        with self._played_lock:
            if not self._played or self._played[-1] is not text:
                self._played.append(text)

    def _produce(self, backend, voice_id, speed, segments) -> None:
        recorder = _SegmentRecorder(segments)
        chunks = backend.stream_segments(recorder, voice_id, speed)
        try:
            for chunk in chunks:
                if self._stop.is_set():
                    return
                text = recorder.current
                self._player.put(chunk.audio, chunk.sample_rate,
                                 on_played=lambda t=text: self._mark_played(t))
                if self._stop.is_set():
                    return
            if not self._stop.is_set():
                self._player.finish()
        except Exception as exc:  # surfaced from wait()
            self._error = exc
            with contextlib.suppress(Exception):
                self._player.abort()
        finally:
            # Release the backend generator and any upstream text stream (e.g.
            # a streaming LLM HTTP response) now, not at garbage collection.
            for closer in (getattr(chunks, "close", None), recorder.close):
                if closer is not None:
                    with contextlib.suppress(Exception):
                        closer()
            self._notify(producer_exiting=True)

    def stop(self) -> None:
        self._stop.set()
        self._player.abort()
        if self._thread is None:
            self._done.set()      # never started: nothing left running
        self._notify()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
        if not self._stop.is_set() and self._error is None:
            if self._thread is not None and self._thread.is_alive():
                return            # timeout elapsed while still synthesizing
            try:
                self._player.wait_drain(timeout)
            finally:
                self._notify()
        if self._error is not None:
            raise self._error

    # -------------------------------------------------------------- state

    def _compute_state(self, producer_exiting: bool = False) -> PlaybackState:
        t = self._thread
        producer_done = t is None or producer_exiting or not t.is_alive()
        if self._error is not None or getattr(self._player, "_error", None) is not None:
            return PlaybackState.FAILED if producer_done else PlaybackState.PLAYING
        if self._stop.is_set():
            if t is None:
                return PlaybackState.CANCELLED
            idle = bool(getattr(self._player, "idle", True))
            return PlaybackState.CANCELLED if producer_done and idle else PlaybackState.STOPPING
        if t is None:
            return PlaybackState.CREATED
        if not producer_done:
            return PlaybackState.PLAYING
        if not bool(getattr(self._player, "idle", True)):
            return PlaybackState.DRAINING
        return PlaybackState.COMPLETED

    @property
    def state(self) -> PlaybackState:
        return self._compute_state()

    def _notify(self, producer_exiting: bool = False) -> None:
        """Report a state change (once per state) to on_state and the event bus."""
        self._report(self._compute_state(producer_exiting))

    def _report(self, new: PlaybackState) -> None:
        with self._report_lock:
            old = self._reported
            if new is old or old.terminal:
                return
            self._reported = new
        if self._on_state is not None:
            with contextlib.suppress(Exception):
                self._on_state(old, new)
        if self._events is not None:
            from openvox.core.events import PlaybackStateChanged
            self._events.publish(PlaybackStateChanged(old=old.value, new=new.value,
                                                      session_id=self._session_id))

    @property
    def done(self) -> bool:
        """True once the worker has exited and playback is finished/aborted."""
        if self._done.is_set():
            return True
        t = self._thread
        if t is None or t.is_alive():
            return False
        if self._stop.is_set() or self._error is not None:
            return True
        return bool(getattr(self._player, "idle", True))

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    @property
    def spoken_text(self) -> str:
        """Text of the segments whose audio reached the output device.

        After a barge-in this is what the listener actually heard (segment
        granularity: a partly played sentence counts as heard)."""
        with self._played_lock:
            return " ".join(self._played)


class _StreamPlayer:
    """Real-time player: a consumer thread drains a queue to a playback
    device (sounddevice by default, any ``PlaybackDevice`` otherwise).
    put() applies backpressure; abort() cuts audio immediately.

    Chunks whose sample rate differs from the open stream are resampled
    (band-limited, with a one-time warning) instead of being played at the
    wrong speed/pitch."""

    def __init__(self, sample_rate: int, queue_size: int, device=None) -> None:
        if device is None:
            from openvox.audio.hal.adapters import SoundDevicePlayback
            device = SoundDevicePlayback()
        self._device = device
        self.on_idle = None           # called once when the consumer thread exits
        self._sr = sample_rate
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_size))
        self._abort = threading.Event()
        self._finished = threading.Event()
        self._stream = None
        self._consumer = None
        self._error = None
        self._warned_sr = False
        self._close_lock = threading.Lock()
        self._loop_done = threading.Event()

    def start(self) -> None:
        self._device.open(AudioFormat(self._sr))
        self._stream = self._device
        self._consumer = threading.Thread(target=self._consume, daemon=True,
                                          name="openvox-tts-player")
        self._consumer.start()

    def _consume(self) -> None:
        try:
            self._consume_loop()
        finally:
            # Idle from here on: the state the handle reports must say so now,
            # not only once somebody calls wait() (a daemon client never does).
            self._loop_done.set()
            if self._finished.is_set() and not self._abort.is_set():
                self.close()      # stop() lets buffered audio play out; frees the device
            cb = self.on_idle
            if cb is not None:
                with contextlib.suppress(Exception):
                    cb()

    def _consume_loop(self) -> None:
        while not self._abort.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._finished.is_set():
                    break
                continue
            if self._abort.is_set():
                break
            audio, on_played = item
            stream = self._stream
            if stream is None:
                break
            try:
                stream.write(np.ascontiguousarray(audio, dtype=np.float32))
            except Exception as exc:
                if not self._abort.is_set():
                    self._error = exc
                    self._abort.set()
                break
            if on_played is not None:
                with contextlib.suppress(Exception):
                    on_played()

    def put(self, audio, sample_rate, on_played=None) -> None:
        if sample_rate and sample_rate != self._sr:
            if not self._warned_sr:
                self._warned_sr = True
                log.warning("Audio chunk is %d Hz but the output stream is %d Hz; "
                            "resampling.", sample_rate, self._sr)
            audio = resample(np.asarray(audio, dtype=np.float32), sample_rate, self._sr)
        # backpressure, but stay responsive to abort so a blocked producer frees
        while not self._abort.is_set():
            try:
                self._queue.put((audio, on_played), timeout=0.1)
                return
            except queue.Full:
                continue

    def finish(self) -> None:
        self._finished.set()

    @property
    def idle(self) -> bool:
        """True when the consumer thread is not (or no longer) playing."""
        return self._consumer is None or self._loop_done.is_set() or not self._consumer.is_alive()

    def abort(self) -> None:
        self._abort.set()
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._device.abort()
        consumer = self._consumer
        if consumer is not None and consumer is not threading.current_thread():
            consumer.join(timeout=1.0)
        self.close()

    def wait_drain(self, timeout: float | None = None) -> None:
        if self._consumer is not None:
            self._consumer.join(timeout)
            if self._consumer.is_alive():
                return            # still playing; caller's timeout elapsed
        self.close()
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        with self._close_lock:
            was_open = self._stream is not None
            self._stream = None
        if was_open:
            with contextlib.suppress(Exception):
                self._device.close()
