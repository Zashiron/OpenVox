"""ROS 2 bridge nodes and audio topic adapters built on ``openvox.Runtime``.

Core OpenVox never imports ``rclpy``; this bridge attaches to a ``Runtime``
via its EventBus and public engine facades. Any transcript published carries
text and confidence only — this bridge never maps speech to robot actions.
"""
from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np

from openvox.audio.types import AudioFormat, AudioFrame, to_mono_float32
from openvox.core.errors import AudioDeviceError
from openvox.core.events import AgentStateChanged, STTFinal, STTPartial
from openvox.integrations.ros2.messages import (
    DiagnosticStatusMsg,
    SpeakFeedback,
    SpeakGoal,
    SpeakResult,
    TranscriptMsg,
)

TOPICS = {
    "stt_partial": "/openvox/stt/partial",
    "stt_final": "/openvox/stt/final",
    "tts_speak": "/openvox/tts/speak",
    "tts_stop": "/openvox/tts/stop",
    "agent_state": "/openvox/agent/state",
    "audio_in": "/openvox/audio/in",
    "audio_out": "/openvox/audio/out",
    "diagnostics": "/diagnostics",
}


class ROSAudioCaptureAdapter:
    """``CaptureDevice`` fed by incoming ROS audio topic buffers."""

    def __init__(self, topic: str = TOPICS["audio_in"], max_queue: int = 128) -> None:
        self.id = f"ros2:{topic}"
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._fmt: AudioFormat | None = None
        self._frame_len = 0
        self._closed = threading.Event()
        self._seq = 0

    def open(self, fmt: AudioFormat, frame_ms: int) -> None:
        self._fmt = fmt
        self._frame_len = max(1, int(fmt.sample_rate * frame_ms / 1000))
        self._closed.clear()

    def push(self, samples: np.ndarray, sample_rate: int) -> None:
        if self._fmt is None or self._closed.is_set():
            return
        mono = to_mono_float32(samples)
        if sample_rate != self._fmt.sample_rate:
            from openvox.audio.resample import resample
            mono = resample(mono, sample_rate, self._fmt.sample_rate)
        try:
            self._q.put_nowait(mono)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._q.get_nowait()
            with contextlib.suppress(queue.Full):
                self._q.put_nowait(mono)

    def frames(self) -> Iterator[AudioFrame]:
        if self._fmt is None:
            raise AudioDeviceError(f"{self.id}: not open")
        fmt = self._fmt
        n = self._frame_len
        buf = np.zeros(0, dtype=np.float32)
        while not self._closed.is_set():
            try:
                chunk = self._q.get(timeout=0.1)
                buf = np.concatenate([buf, chunk]) if len(buf) else chunk
            except queue.Empty:
                continue
            while len(buf) >= n and not self._closed.is_set():
                frame, buf = buf[:n], buf[n:]
                yield AudioFrame(frame, fmt, t_start=self._seq * n / fmt.sample_rate,
                                 seq=self._seq, source_id=self.id)
                self._seq += 1

    def close(self) -> None:
        self._closed.set()


class ROSAudioPlaybackAdapter:
    """``PlaybackDevice`` publishing synthesized PCM chunks onto a ROS audio topic."""

    def __init__(self, publisher: Any, topic: str = TOPICS["audio_out"]) -> None:
        self.id = f"ros2:{topic}"
        self._pub = publisher
        self._fmt: AudioFormat | None = None
        self._aborted = False

    def open(self, fmt: AudioFormat) -> None:
        self._fmt = fmt
        self._aborted = False

    def write(self, samples: np.ndarray) -> None:
        if self._fmt is None:
            raise AudioDeviceError(f"{self.id}: not open")
        if self._aborted:
            return
        self._pub(np.ascontiguousarray(samples, dtype=np.float32), self._fmt.sample_rate)

    def latency(self) -> float:
        return 0.0

    def abort(self) -> None:
        self._aborted = True

    def close(self) -> None:
        pass


class OpenVoxROSBridge:
    """Connects an ``openvox.Runtime`` to ROS 2 publishers/services/actions."""

    def __init__(self, runtime, *, publish_fn=None) -> None:
        self.runtime = runtime
        self._publish = publish_fn or (lambda topic, msg: None)
        self._sub = None
        self._active_handles: list[Any] = []
        self._lock = threading.Lock()

    def start(self) -> "OpenVoxROSBridge":
        if self.runtime.state.value != "running":
            self.runtime.start()
        self._sub = self.runtime.events.subscribe(self._on_event)
        return self

    def stop(self) -> None:
        if self._sub is not None:
            self._sub.close()
            self._sub = None
        self.handle_tts_stop()

    def _on_event(self, ev) -> None:
        if isinstance(ev, STTPartial):
            self._publish(TOPICS["stt_partial"], TranscriptMsg(
                utterance_id=ev.utterance_id, text=ev.text, is_partial=True,
                end=ev.t_audio_end,
            ))
        elif isinstance(ev, STTFinal):
            self._publish(TOPICS["stt_final"], TranscriptMsg(
                utterance_id=ev.utterance_id, text=ev.text, is_partial=False,
                start=ev.start, end=ev.end,
                language=ev.language or "",
                avg_logprob=float(ev.avg_logprob or 0.0),
                no_speech_prob=float(ev.no_speech_prob or 0.0),
                speaker=ev.speaker or "",
            ))
        elif isinstance(ev, AgentStateChanged):
            self._publish(TOPICS["agent_state"], {"old": ev.old, "new": ev.new, "reason": ev.reason})

    def handle_speak_action(self, goal: SpeakGoal, *,
                            on_feedback=None, cancel_check=None) -> SpeakResult:
        tts = self.runtime.tts()
        kwargs: dict[str, Any] = {}
        if goal.voice:
            kwargs["voice"] = goal.voice
        if goal.speed:
            kwargs["speed"] = goal.speed
        handle = tts.say_stream(goal.text, **kwargs)
        with self._lock:
            self._active_handles.append(handle)
        try:
            while not handle.done:
                if cancel_check is not None and cancel_check():
                    handle.stop()
                    break
                if on_feedback is not None:
                    on_feedback(SpeakFeedback(state=handle.state.value, spoken_text=handle.spoken_text))
                threading.Event().wait(0.05)
            handle.wait(timeout=2.0)
            return SpeakResult(
                completed=(handle.state.value == "completed"),
                cancelled=(handle.state.value == "cancelled"),
                spoken_text=handle.spoken_text,
            )
        except Exception as exc:
            return SpeakResult(completed=False, cancelled=False,
                               spoken_text=handle.spoken_text, error=str(exc))
        finally:
            with self._lock:
                if handle in self._active_handles:
                    self._active_handles.remove(handle)

    def handle_tts_stop(self) -> tuple[bool, str]:
        with self._lock:
            handles = list(self._active_handles)
        for h in handles:
            with contextlib.suppress(Exception):
                h.stop()
        return True, f"stopped {len(handles)} playback session(s)"

    def build_diagnostics(self) -> DiagnosticStatusMsg:
        h = self.runtime.health()
        level = 0
        msg = f"state={h.get('state')} policy={h.get('policy')}"
        if h.get("capture_error"):
            level = 2
            msg = f"capture_error: {h['capture_error']}"
        elif h.get("state") != "running":
            level = 1
        values = {
            "state": str(h.get("state")),
            "policy": str(h.get("policy")),
            "offline": str(h.get("offline")),
            "capture_running": str(h.get("capture_running")),
        }
        diag = DiagnosticStatusMsg(name="openvox_runtime", level=level, message=msg, values=values)
        self._publish(TOPICS["diagnostics"], diag)
        return diag
