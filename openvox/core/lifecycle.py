import enum
import threading

from openvox.core.errors import LifecycleError


class LifecycleState(enum.Enum):
    CREATED = "created"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


_ALLOWED = {
    LifecycleState.CREATED: {LifecycleState.STARTING, LifecycleState.STOPPED},
    LifecycleState.STARTING: {LifecycleState.RUNNING, LifecycleState.FAILED, LifecycleState.STOPPING},
    LifecycleState.RUNNING: {LifecycleState.STOPPING, LifecycleState.FAILED},
    LifecycleState.STOPPING: {LifecycleState.STOPPED, LifecycleState.FAILED},
    LifecycleState.FAILED: {LifecycleState.STOPPING, LifecycleState.STOPPED},
    LifecycleState.STOPPED: set(),
}


class Lifecycle:
    """A small thread-safe state holder that rejects illegal transitions."""

    def __init__(self, on_change=None) -> None:
        self._state = LifecycleState.CREATED
        self._lock = threading.Lock()
        self._on_change = on_change

    @property
    def state(self) -> LifecycleState:
        return self._state

    def to(self, new: LifecycleState, reason: str = "") -> LifecycleState:
        with self._lock:
            old = self._state
            if new not in _ALLOWED[old]:
                raise LifecycleError(f"illegal lifecycle transition {old.value} -> {new.value}")
            self._state = new
        if self._on_change is not None:
            self._on_change(old, new, reason)
        return old
