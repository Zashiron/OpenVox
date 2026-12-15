"""In-process, typed publish/subscribe for runtime events.

``publish`` never blocks: each subscriber has its own bounded queue and its
own delivery thread, so a slow subscriber cannot stall audio threads or other
subscribers. When a subscriber's queue is full the event is dropped for that
subscriber only, counted, and reported to it as a :class:`BusOverflow`
before its next delivered event.
"""
from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    """Base class of every runtime event."""
    session_id: str | None = field(default=None, kw_only=True)
    ts: float = field(default_factory=time.monotonic, kw_only=True)

    @property
    def type(self) -> str:
        return type(self).__name__


# ---- runtime -----------------------------------------------------------------

@dataclass(frozen=True)
class RuntimeStateChanged(Event):
    old: str
    new: str
    reason: str = ""


@dataclass(frozen=True)
class BusOverflow(Event):
    dropped: int


# ---- audio -------------------------------------------------------------------

@dataclass(frozen=True)
class CaptureOpened(Event):
    device: str
    sample_rate: int


@dataclass(frozen=True)
class CaptureClosed(Event):
    device: str
    reason: str = ""


@dataclass(frozen=True)
class CaptureGap(Event):
    """A capture-bus reader fell behind and skipped ``frames`` frames."""
    reader: str
    frames: int


@dataclass(frozen=True)
class CaptureLost(Event):
    """The capture device failed; the bus is trying to reopen it."""
    device: str
    error: str


@dataclass(frozen=True)
class CaptureRecovered(Event):
    device: str
    after_s: float
    attempts: int


@dataclass(frozen=True)
class DuplexState(Event):
    """``state``: "full_duplex", "warming_up", "half_duplex" or "disabled"."""
    state: str
    reason: str = ""


@dataclass(frozen=True)
class PlaybackStateChanged(Event):
    old: str
    new: str


# ---- engines -----------------------------------------------------------------

@dataclass(frozen=True)
class STTSpeechStarted(Event):
    utterance_id: str = ""
    t: float = 0.0


@dataclass(frozen=True)
class STTSpeechEnded(Event):
    utterance_id: str = ""
    t: float = 0.0


@dataclass(frozen=True)
class STTPartial(Event):
    text: str
    committed: str
    volatile: str
    utterance_id: str = ""
    t_audio_end: float = 0.0


@dataclass(frozen=True)
class STTFinal(Event):
    text: str
    start: float
    end: float
    utterance_id: str = ""
    language: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    speaker: str | None = None


@dataclass(frozen=True)
class AgentStateChanged(Event):
    old: str
    new: str
    reason: str = ""


@dataclass(frozen=True)
class ErrorEvent(Event):
    source: str
    code: str
    message: str


_STOP = object()
_ids = itertools.count(1)


class Subscription:
    def __init__(self, bus: "EventBus", callback: Callable[[Event], Any],
                 types: tuple[type, ...] | None, maxsize: int, name: str) -> None:
        self.name = name
        self.dropped = 0
        self._bus = bus
        self._callback = callback
        self._types = types
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._pending_overflow = 0
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"openvox-bus-{name}")
        self._thread.start()

    def wants(self, event: Event) -> bool:
        return self._types is None or isinstance(event, self._types)

    def offer(self, event: Event) -> None:
        with self._lock:
            self._idle.clear()          # before put: the consumer may set it right after
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                self.dropped += 1
                self._pending_overflow += 1

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            with self._lock:
                dropped, self._pending_overflow = self._pending_overflow, 0
            try:
                if dropped:
                    self._callback(BusOverflow(dropped=dropped))
                self._callback(item)
            except Exception:
                log.exception("event subscriber %s raised", self.name)
            finally:
                if self._queue.empty():
                    self._idle.set()

    def flush(self, timeout: float | None = None) -> bool:
        """Block until every queued event has been delivered."""
        return self._idle.wait(timeout)

    def close(self) -> None:
        self._bus._remove(self)
        self._queue.put(_STOP)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


class EventBus:
    def __init__(self) -> None:
        self._subs: list[Subscription] = []
        self._lock = threading.Lock()

    def subscribe(self, callback: Callable[[Event], Any], *types: type,
                  maxsize: int = 1024, name: str | None = None) -> Subscription:
        """Deliver events (optionally only the given types) to ``callback``
        on a dedicated thread. Returns a handle with ``close()``/``flush()``."""
        sub = Subscription(self, callback, tuple(types) or None, maxsize,
                           name or f"sub{next(_ids)}")
        with self._lock:
            self._subs.append(sub)
        return sub

    def publish(self, event: Event) -> None:
        with self._lock:
            subs = list(self._subs)
        for sub in subs:
            if sub.wants(event):
                sub.offer(event)

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._lock:
            subs = list(self._subs)
        return all(s.flush(max(0.0, deadline - time.monotonic())) for s in subs)

    def close(self) -> None:
        with self._lock:
            subs = list(self._subs)
        for s in subs:
            s.close()

    def _remove(self, sub: Subscription) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)


class NullBus(EventBus):
    """A bus that discards everything (used when no runtime is attached)."""

    def publish(self, event: Event) -> None:
        pass
