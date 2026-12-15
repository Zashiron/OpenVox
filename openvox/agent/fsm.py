"""Formal VoiceAgent finite-state machine (spec section 11)."""
from __future__ import annotations

import contextlib
import enum
import threading
from typing import Callable


class AgentState(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    UNDERSTANDING = "understanding"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    RECOVERING = "recovering"
    STOPPING = "stopping"
    SHUTDOWN = "shutdown"


_TRANSITIONS: dict[AgentState, frozenset[AgentState]] = {
    AgentState.IDLE: frozenset({AgentState.LISTENING, AgentState.STOPPING}),
    AgentState.LISTENING: frozenset({
        AgentState.UNDERSTANDING, AgentState.THINKING, AgentState.ERROR, AgentState.STOPPING,
    }),
    AgentState.UNDERSTANDING: frozenset({
        AgentState.THINKING, AgentState.LISTENING, AgentState.ERROR, AgentState.STOPPING,
    }),
    AgentState.THINKING: frozenset({
        AgentState.SPEAKING, AgentState.LISTENING, AgentState.INTERRUPTED,
        AgentState.ERROR, AgentState.STOPPING,
    }),
    AgentState.SPEAKING: frozenset({
        AgentState.LISTENING, AgentState.INTERRUPTED, AgentState.ERROR, AgentState.STOPPING,
    }),
    AgentState.INTERRUPTED: frozenset({
        AgentState.THINKING, AgentState.LISTENING, AgentState.ERROR, AgentState.STOPPING,
    }),
    AgentState.ERROR: frozenset({
        AgentState.RECOVERING, AgentState.STOPPING,
    }),
    AgentState.RECOVERING: frozenset({
        AgentState.LISTENING, AgentState.STOPPING,
    }),
    AgentState.STOPPING: frozenset({AgentState.SHUTDOWN}),
    AgentState.SHUTDOWN: frozenset(),
}


class AgentStateMachine:
    """Explicit state machine with validated transitions and EventBus publishing."""

    def __init__(self, *, events=None, session_id: str | None = None,
                 on_state: Callable[[str], None] | None = None) -> None:
        self._state = AgentState.IDLE
        self._lock = threading.Lock()
        self._events = events
        self._session_id = session_id
        self._on_state = on_state

    @property
    def state(self) -> AgentState:
        with self._lock:
            return self._state

    def transition(self, target: AgentState, reason: str = "") -> AgentState:
        with self._lock:
            old = self._state
            if old is target:
                return target
            allowed = _TRANSITIONS.get(old, frozenset())
            if target not in allowed:
                raise ValueError(f"invalid agent transition: {old.value} -> {target.value}")
            self._state = target

        if self._on_state is not None and target in (
            AgentState.LISTENING, AgentState.THINKING, AgentState.SPEAKING, AgentState.INTERRUPTED
        ):
            with contextlib.suppress(Exception):
                self._on_state(target.value)

        if self._events is not None:
            from openvox.core.events import AgentStateChanged
            self._events.publish(AgentStateChanged(
                old=old.value, new=target.value, reason=reason, session_id=self._session_id,
            ))
        return target
