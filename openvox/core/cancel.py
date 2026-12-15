"""Cooperative cancellation tokens for OpenVox engines and pipelines."""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable

from openvox.core.errors import CancelledError


class CancelToken:
    """Thread-safe cooperative cancellation signal.

    Callers pass a token to long-running operations (STT streams, LLM
    responses, TTS synthesis, model inference). Calling :meth:`cancel` wakes
    any waiter and runs registered callbacks once.
    """

    def __init__(self, reason: str = "cancelled") -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason = reason
        self._callbacks: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def cancel(self, reason: str | None = None) -> bool:
        """Signal cancellation. Returns True on the first call, False thereafter."""
        with self._lock:
            if self._event.is_set():
                return False
            if reason is not None:
                self._reason = reason
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for cb in callbacks:
            with contextlib.suppress(Exception):
                cb()
        return True

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledError(self.reason)

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Register a callback invoked on cancellation (or immediately if already cancelled)."""
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._callbacks.append(callback)
        if run_now:
            with contextlib.suppress(Exception):
                callback()
