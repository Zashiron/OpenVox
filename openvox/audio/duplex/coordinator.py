"""The duplex coordinator (spec section 7.6).

It ties playback and capture together so the echo canceller sees what the
speaker is playing:

* every playback device handed out by the runtime is wrapped in a tap that
  copies each write (resampled to the capture rate) into a reference FIFO;
* the capture bus calls :meth:`DuplexCoordinator.process` on every
  microphone frame *in the capture thread*, before any reader sees it; the
  coordinator pulls the same number of reference samples (silence when
  nothing is playing) and runs the canceller.

Timing: a chunk enters the FIFO when it is handed to the device, so the
reference leads the acoustic echo by the output latency plus the acoustic
path, which an adaptive canceller (or WebRTC's delay estimator) absorbs.
Pulling at the capture rate paces the FIFO in real time. When playback is
aborted (barge-in) the FIFO is cleared at once: otherwise the canceller
would "remove" echo that never reaches the microphone and inject it instead.

Fallbacks are explicit: while the canceller is still learning the room the
microphone is muted during playback (warm-up guard), and if processing
cannot keep up with real time the coordinator switches to half duplex
(microphone muted while playing) and reports it.
"""
from __future__ import annotations

import collections
import logging
import threading
import time

import numpy as np

from openvox.audio.duplex.aec import WarmupGuard, comfort_noise, create_echo_canceller
from openvox.audio.resample import StreamResampler
from openvox.audio.types import AudioFormat, AudioFrame
from openvox.core.events import DuplexState, EventBus, NullBus

log = logging.getLogger(__name__)


class ReferenceFIFO:
    """Far-end samples at the capture rate, pushed by playback, pulled by capture."""

    def __init__(self, max_s: float, sample_rate: int) -> None:
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._len = 0
        self._max = int(max_s * sample_rate)
        self._lock = threading.Lock()
        self.overflowed = 0

    def push(self, samples: np.ndarray) -> None:
        if not len(samples):
            return
        with self._lock:
            self._chunks.append(np.asarray(samples, np.float32))
            self._len += len(samples)
            while self._len > self._max and self._chunks:      # bounded memory
                drop = self._chunks.popleft()
                self._len -= len(drop)
                self.overflowed += len(drop)

    def pull(self, n: int) -> np.ndarray:
        out = np.zeros(n, np.float32)
        with self._lock:
            i = 0
            while i < n and self._chunks:
                head = self._chunks[0]
                k = min(n - i, len(head))
                out[i:i + k] = head[:k]
                if k == len(head):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = head[k:]
                self._len -= k
                i += k
        return out

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._len = 0

    @property
    def buffered(self) -> int:
        return self._len


class TappedPlayback:
    """A PlaybackDevice that also feeds the coordinator's reference FIFO."""

    def __init__(self, inner, coordinator: "DuplexCoordinator") -> None:
        self.inner = inner
        self.id = f"aec-tap:{getattr(inner, 'id', 'playback')}"
        self._coord = coordinator
        self._resampler: StreamResampler | None = None
        self._lock = threading.Lock()

    def open(self, fmt: AudioFormat) -> None:
        self.inner.open(fmt)
        with self._lock:
            self._resampler = StreamResampler(fmt.sample_rate, self._coord.sample_rate)
        self._coord._playback_opened(self)

    def write(self, samples: np.ndarray) -> None:
        with self._lock:
            rs = self._resampler
            ref = rs.process(np.asarray(samples, np.float32)) if rs is not None else None
        if ref is not None:
            self._coord.reference.push(ref)
        self.inner.write(samples)

    def latency(self) -> float:
        return self.inner.latency()

    def abort(self) -> None:
        self._coord.reference.clear()          # audio that will never play
        self.inner.abort()

    def close(self) -> None:
        self.inner.close()
        self._coord._playback_closed(self)


class DuplexCoordinator:
    def __init__(self, sample_rate: int, *, backend: str = "auto", warmup_s: float = 2.0,
                 noise_suppression: bool = False, auto_gain_control: bool = False,
                 overload_ratio: float = 0.8, events: EventBus | None = None,
                 session_id: str | None = None, aec=None) -> None:
        self.sample_rate = sample_rate
        if aec is None:
            aec = create_echo_canceller(backend, sample_rate, noise_suppression=noise_suppression,
                                        auto_gain_control=auto_gain_control)
        self.aec = aec if isinstance(aec, WarmupGuard) or warmup_s <= 0 or aec.name == "none" \
            else WarmupGuard(aec, warmup_s=warmup_s)
        self.reference = ReferenceFIFO(max_s=30.0, sample_rate=sample_rate)
        self._events = events or NullBus()
        self._session_id = session_id
        self._overload_ratio = overload_ratio
        self._load = 0.0                          # EMA of processing time / frame duration
        self._frames = 0
        self._half_duplex_reason: str | None = None
        self._far_hangover = 0
        self._state = None
        self._players: set = set()
        self._lock = threading.Lock()
        self._report_state()

    # ------------------------------------------------------------ playback side

    def wrap_playback(self, device) -> TappedPlayback:
        return TappedPlayback(device, self)

    def _playback_opened(self, tap) -> None:
        with self._lock:
            self._players.add(tap)

    def _playback_closed(self, tap) -> None:
        with self._lock:
            self._players.discard(tap)

    # ------------------------------------------------------------ capture side

    def process(self, frame: AudioFrame) -> AudioFrame:
        """Capture-thread hook: echo-cancel one microphone frame."""
        mic = frame.samples
        if mic.ndim != 1:
            mic = mic.mean(axis=1).astype(np.float32)
        n = len(mic)
        ref = self.reference.pull(n)
        far_active = bool(np.any(ref))
        if far_active:
            self._far_hangover = int(0.3 * self.sample_rate)
        else:
            self._far_hangover = max(0, self._far_hangover - n)

        if self._half_duplex_reason is not None:
            out = comfort_noise(len(mic), mic) if (far_active or self._far_hangover) else mic
        else:
            t0 = time.perf_counter()
            try:
                out = self.aec.process(mic, ref)
            except Exception as exc:              # never kill the capture thread
                self._go_half_duplex(f"echo canceller failed: {exc}")
                out = comfort_noise(len(mic), mic) if far_active else mic
            else:
                dt = time.perf_counter() - t0
                self._load = 0.95 * self._load + 0.05 * (dt * self.sample_rate / max(n, 1))
                self._frames += 1
                if self._frames > 50 and self._load > self._overload_ratio:
                    self._go_half_duplex(f"echo cancellation uses {self._load:.0%} of real "
                                         "time; the CPU cannot keep up")
        self._report_state()
        return AudioFrame(np.asarray(out, np.float32), frame.fmt, t_start=frame.t_start,
                          seq=frame.seq, source_id=frame.source_id)

    def _go_half_duplex(self, reason: str) -> None:
        if self._half_duplex_reason is None:
            self._half_duplex_reason = reason
            log.warning("Falling back to half duplex: %s", reason)

    # ------------------------------------------------------------ state

    @property
    def state(self) -> str:
        if self._half_duplex_reason is not None:
            return "half_duplex"
        if getattr(self.aec, "name", "none") == "none":
            return "disabled"
        if getattr(self.aec, "warming_up", False):
            return "warming_up"
        return "full_duplex"

    def _report_state(self) -> None:
        s = self.state
        if s != self._state:
            self._state = s
            reason = {"half_duplex": self._half_duplex_reason or "",
                      "warming_up": "learning the echo path; mic muted during playback",
                      "disabled": "no echo cancellation configured",
                      "full_duplex": "echo canceller converged"}[s]
            self._events.publish(DuplexState(state=s, reason=reason, session_id=self._session_id))

    def reset(self) -> None:
        """Forget the learned echo path (e.g. after switching devices)."""
        self.reference.clear()
        self.aec.reset()
        self._half_duplex_reason = None
        self._load = 0.0
        self._frames = 0
        self._report_state()

    def stats(self) -> dict:
        return {"state": self.state, "reason": self._half_duplex_reason,
                "load": round(self._load, 3), "reference_buffered_s":
                    round(self.reference.buffered / self.sample_rate, 2),
                "reference_overflow_s": round(self.reference.overflowed / self.sample_rate, 2),
                "aec": self.aec.stats()}
