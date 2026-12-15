"""The OpenVox runtime: owns configuration, policy, the event bus and the
audio devices, and hands out engines that share them.

    with Runtime.from_config("openvox.toml") as rt:
        stt, tts = rt.stt(), rt.tts()
        for event in stt.stream():           # a reader on the shared capture bus
            ...
        tts.say_stream("Hello.").wait()      # plays through the runtime's output

Engines built by a runtime share one microphone: every ``stt.stream()`` is an
independent reader on the same capture bus, so a voice agent's listener and
its barge-in watcher no longer open the device twice. Engines built without
a runtime behave exactly as in OpenVox 1.x.
"""
from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import threading
import uuid
from typing import Any, Callable

from openvox.core.config import OpenVoxConfig, load_config
from openvox.core.errors import LifecycleError
from openvox.core.events import EventBus, RuntimeStateChanged
from openvox.core.lifecycle import Lifecycle, LifecycleState

log = logging.getLogger(__name__)

_POLICY_ENV = (
    "OPENVOX_OFFLINE",
    "OPENVOX_CACHE_DIR",
    "OPENVOX_RUNTIME_POLICY",
    "OPENVOX_LOGGING_AUDIT_PATH",
    "OPENVOX_MODELS_STORE_DIR",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


class _ReadOnlyProxy:
    """Prevents mutating configuration fields in sovereign mode once started."""

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name: str) -> Any:
        val = getattr(object.__getattribute__(self, "_target"), name)
        if dataclasses.is_dataclass(val):
            return _ReadOnlyProxy(val)
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        from openvox.core.errors import PolicyError
        raise PolicyError("configuration is read-only after start in sovereign mode")

    def __repr__(self) -> str:
        return repr(object.__getattribute__(self, "_target"))


class Runtime:
    def __init__(self, config: OpenVoxConfig | None = None, *,
                 capture_device=None,
                 playback_factory: Callable[[], Any] | None = None) -> None:
        """``capture_device``: a ``CaptureDevice`` to use instead of the
        configured microphone (a file, an array, a ROS topic, a test double).
        ``playback_factory``: returns a fresh ``PlaybackDevice`` per playback
        session (default: the configured sounddevice output)."""
        self._raw_config = config if config is not None else OpenVoxConfig()
        self.session_id = uuid.uuid4().hex[:12]
        self.events = EventBus()
        self._lifecycle = Lifecycle(on_change=self._publish_state)
        self._capture_device = capture_device
        self._playback_factory = playback_factory
        self._capture_bus = None
        self._duplex = None
        self._model_manager = None
        self._profile_manager = None
        self._audit = None
        self._lock = threading.RLock()
        self._saved_env: dict[str, str | None] = {}

    @property
    def config(self):
        if self._raw_config.runtime.policy == "sovereign" and self.state is LifecycleState.RUNNING:
            return _ReadOnlyProxy(self._raw_config)
        return self._raw_config

    @classmethod
    def from_config(cls, path: str | os.PathLike | None = None, **kwargs) -> "Runtime":
        from openvox.core.config_schema import resolve_existing_config_path
        resolved = resolve_existing_config_path(path)
        return cls(load_config(resolved), **kwargs)

    # ---------------------------------------------------------------- lifecycle

    @property
    def state(self) -> LifecycleState:
        return self._lifecycle.state

    def _publish_state(self, old: LifecycleState, new: LifecycleState, reason: str) -> None:
        self.events.publish(RuntimeStateChanged(old=old.value, new=new.value, reason=reason,
                                                session_id=self.session_id))

    def start(self) -> "Runtime":
        with self._lock:
            if self.state is LifecycleState.RUNNING:
                return self
            self._lifecycle.to(LifecycleState.STARTING)
            try:
                self.config.validate()
                self._apply_policy()
            except Exception as exc:
                self._lifecycle.to(LifecycleState.FAILED, str(exc))
                self._restore_env()
                raise
            self._lifecycle.to(LifecycleState.RUNNING)
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Close devices, unload models, restore the process environment. Idempotent."""
        with self._lock:
            state = self.state
            if state in (LifecycleState.STOPPED, LifecycleState.STOPPING):
                return
            if state is LifecycleState.CREATED:
                self._lifecycle.to(LifecycleState.STOPPED)
                return
            self._lifecycle.to(LifecycleState.STOPPING)
            bus, self._capture_bus = self._capture_bus, None
            self._duplex = None
            mgr, self._model_manager = self._model_manager, None
            if mgr is not None:
                with contextlib.suppress(Exception):
                    mgr.close()
            if bus is not None:
                with contextlib.suppress(Exception):
                    bus.stop(timeout=timeout)
            self._restore_env()
            self._lifecycle.to(LifecycleState.STOPPED)
        self.events.flush(timeout=1.0)
        self.events.close()

    def __enter__(self) -> "Runtime":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _require_running(self) -> None:
        if self.state is LifecycleState.CREATED:
            self.start()
        elif self.state is not LifecycleState.RUNNING:
            raise LifecycleError(f"runtime is {self.state.value}, not running")

    # ---------------------------------------------------------------- policy

    def _apply_policy(self) -> None:
        """Make the process-wide switches the engines read match the config.

        The previous values are restored by ``stop()``."""
        cfg = self._raw_config
        offline = cfg.runtime.policy == "sovereign" or not cfg.models.allow_download
        self._saved_env = {k: os.environ.get(k) for k in _POLICY_ENV}
        os.environ["OPENVOX_RUNTIME_POLICY"] = cfg.runtime.policy
        if offline:
            os.environ["OPENVOX_OFFLINE"] = "1"
            from openvox._paths import apply_offline_env
            apply_offline_env()
        if cfg.models.cache_dir:
            os.environ["OPENVOX_CACHE_DIR"] = os.path.abspath(cfg.models.cache_dir)
        if cfg.logging.audit_path:
            os.environ["OPENVOX_LOGGING_AUDIT_PATH"] = os.path.abspath(cfg.logging.audit_path)
        if cfg.models.store_dir:                 # engines resolve models from this store
            os.environ["OPENVOX_MODELS_STORE_DIR"] = os.path.abspath(cfg.models.store_dir)

    def _restore_env(self) -> None:
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._saved_env = {}

    @property
    def offline(self) -> bool:
        from openvox._paths import offline_mode
        return offline_mode()

    @property
    def sovereign(self) -> bool:
        return self._raw_config.runtime.policy == "sovereign"

    @property
    def audit(self):
        with self._lock:
            if self._audit is None:
                from openvox.core.audit import AuditLog
                self._audit = AuditLog(self._raw_config.logging.audit_path)
            return self._audit

    @property
    def models(self):
        self._require_running()
        with self._lock:
            if self._model_manager is None:
                from openvox.models.manager import ModelManager
                from openvox.models.store import ModelStore
                store = ModelStore(
                    root=self._raw_config.models.store_dir,
                    sovereign=self.sovereign,
                    verify_on_load=self._raw_config.models.verify_on_load or self.sovereign,
                    audit=self.audit,
                )
                self._model_manager = ModelManager(
                    store=store,
                    max_memory_mb=self._raw_config.models.max_memory_mb,
                    events=self.events,
                    session_id=self.session_id,
                    audit=self.audit,
                )
            return self._model_manager

    @property
    def profiles(self):
        self._require_running()
        with self._lock:
            if self._profile_manager is None:
                from openvox.profiles.manager import ProfileManager
                self._profile_manager = ProfileManager(
                    root=self._raw_config.profiles.dir,
                    sovereign=self.sovereign,
                    audit=self.audit,
                )
            return self._profile_manager

    # ---------------------------------------------------------------- audio

    @property
    def duplex(self):
        """The duplex coordinator (echo cancellation), or None with aec = "none"."""
        self._require_running()
        with self._lock:
            if self._duplex is None and self.config.audio.aec != "none":
                from openvox.audio.duplex.coordinator import DuplexCoordinator
                a = self.config.audio
                self._duplex = DuplexCoordinator(
                    a.capture_rate, backend=a.aec, warmup_s=a.aec_warmup_s,
                    noise_suppression=a.noise_suppression,
                    auto_gain_control=a.auto_gain_control,
                    events=self.events, session_id=self.session_id)
            return self._duplex

    def capture_bus(self):
        """The shared capture bus, opening the input device on first use."""
        self._require_running()
        with self._lock:
            bus = self._capture_bus
            if bus is not None and bus.running:
                return bus
            if bus is not None:                       # device ended or failed: reopen
                with contextlib.suppress(Exception):
                    bus.stop()
            from openvox.audio.bus import CaptureBus
            from openvox.audio.types import AudioFormat
            a = self.config.audio
            device = self._capture_device
            if device is None:
                from openvox.audio.hal.adapters import SoundDeviceCapture
                device = SoundDeviceCapture(a.input_device, max_queue_s=a.capture_buffer_s)
            duplex = self.duplex
            bus = CaptureBus(device, AudioFormat(a.capture_rate), frame_ms=a.frame_ms,
                             buffer_s=a.capture_buffer_s, reader_lag_s=a.reader_lag_s,
                             events=self.events, session_id=self.session_id,
                             processor=duplex.process if duplex is not None else None,
                             reconnect=a.reconnect)
            bus.start()
            self._capture_bus = bus
            return bus

    def playback_device(self):
        """A fresh playback device for one playback session."""
        self._require_running()
        if self._playback_factory is not None:
            device = self._playback_factory()
        else:
            from openvox.audio.hal.adapters import SoundDevicePlayback
            device = SoundDevicePlayback(self.config.audio.output_device)
        duplex = self.duplex
        return duplex.wrap_playback(device) if duplex is not None else device

    # ---------------------------------------------------------------- engines

    def stt(self, **kwargs):
        """An STTEngine reading from the shared capture bus. Keyword arguments
        go to ``STTEngine`` (e.g. ``backend=``, ``vad=`` for injection)."""
        self._require_running()
        from openvox.stt import STTEngine
        return STTEngine(config=dataclasses.replace(self._raw_config.stt), runtime=self, **kwargs)

    def tts(self, **kwargs):
        self._require_running()
        from openvox.tts import TTSEngine
        return TTSEngine(config=dataclasses.replace(self._raw_config.tts), runtime=self, **kwargs)

    def agent(self, llm, *, stt=None, tts=None, **kwargs):
        """A VoiceAgent on this runtime's STT and TTS (built if not given)."""
        self._require_running()
        from openvox.agent import VoiceAgent
        kwargs.setdefault("config", dataclasses.replace(self._raw_config.agent))
        kwargs.setdefault("events", self.events)
        kwargs.setdefault("session_id", self.session_id)
        return VoiceAgent(llm, stt if stt is not None else self.stt(),
                          tts if tts is not None else self.tts(), **kwargs)

    def clone(self, **kwargs):
        """A VoiceCloneEngine configured from the unified [clone] section."""
        self._require_running()
        from openvox.clone import VoiceCloneEngine
        return VoiceCloneEngine(config=dataclasses.replace(self._raw_config.clone), **kwargs)

    def enroll(self, **kwargs):
        """A VoiceEnrollEngine configured from the unified [enroll] section."""
        self._require_running()
        from openvox.enroll import VoiceEnrollEngine
        return VoiceEnrollEngine(config=dataclasses.replace(self._raw_config.enroll), **kwargs)

    def enhance(self, **kwargs):
        """An EnhanceEngine configured from the unified [enhance] section."""
        self._require_running()
        from openvox.enhance import EnhanceEngine
        return EnhanceEngine(config=dataclasses.replace(self._raw_config.enhance), **kwargs)

    # ---------------------------------------------------------------- health

    def health(self) -> dict:
        bus = self._capture_bus
        mgr = self._model_manager
        return {
            "state": self.state.value,
            "session_id": self.session_id,
            "policy": self._raw_config.runtime.policy,
            "offline": self.offline,
            "capture": bus.stats() if bus is not None else None,
            "capture_running": bool(bus is not None and bus.running),
            "capture_error": str(bus.error) if bus is not None and bus.error else None,
            "duplex": self._duplex.stats() if self._duplex is not None else None,
            "models": mgr.health() if mgr is not None else None,
        }
