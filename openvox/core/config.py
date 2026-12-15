"""Unified, versioned OpenVox configuration.

One TOML file with a section per subsystem::

    config_version = 2
    [runtime]  policy = "development"
    [audio]    capture_rate = 16000
    [models]   allow_download = true
    [stt]      model = "base"
    [tts]      voice = "af_heart"
    [agent]    barge_in = true

Precedence (lowest to highest): built-in defaults, the file, environment
variables ``OPENVOX_<SECTION>_<KEY>``, explicit ``overrides``. Unknown
sections or keys, wrong types and out-of-range values raise ConfigError.

A version-1 file (the old STT-only TOML, with STT keys at top level) is
accepted as the ``[stt]`` section with a DeprecationWarning.
"""
from __future__ import annotations

import dataclasses
import os
import tomllib
import types
import typing
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from openvox.core.errors import ConfigError

CONFIG_VERSION = 2
POLICIES = ("development", "sovereign")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_NONE = {"", "none", "null"}


@dataclass
class RuntimeConfig:
    policy: str = "development"

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {self.policy!r}")


@dataclass
class AudioConfig:
    # Device index or (part of a) name; None = the system default.
    input_device: str | None = None
    output_device: str | None = None
    capture_rate: int = 16000        # rate the capture device is opened at
    frame_ms: int = 32
    capture_buffer_s: float = 10.0   # capture-bus history kept for readers
    reader_lag_s: float = 5.0        # a reader further behind skips ahead
    # Echo cancellation for full duplex: "auto" (WebRTC AEC3 when the livekit
    # package is installed, else the built-in numpy canceller), "webrtc",
    # "numpy" or "none" (headphones; barge-in then hears the device itself).
    aec: str = "auto"
    aec_warmup_s: float = 2.0        # mic muted during playback until the echo path is learned
    noise_suppression: bool = False  # WebRTC backend only
    auto_gain_control: bool = False  # WebRTC backend only
    reconnect: bool = True           # reopen the microphone after it is unplugged

    def __post_init__(self) -> None:
        if self.capture_rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            raise ValueError(f"capture_rate {self.capture_rate} is not a supported rate")
        if not 10 <= self.frame_ms <= 100:
            raise ValueError("frame_ms must be in [10, 100]")
        if self.capture_buffer_s <= 0 or self.reader_lag_s <= 0:
            raise ValueError("capture_buffer_s and reader_lag_s must be > 0")
        if self.reader_lag_s > self.capture_buffer_s:
            raise ValueError("reader_lag_s cannot exceed capture_buffer_s")
        if self.aec not in ("auto", "webrtc", "hybrid", "numpy", "none"):
            raise ValueError("aec must be 'auto', 'webrtc', 'hybrid', 'numpy' or 'none'")
        if self.aec in ("webrtc", "hybrid") and self.capture_rate not in (8000, 16000, 32000, 48000):
            raise ValueError(f"aec = {self.aec!r} needs capture_rate 8000, 16000, 32000 or 48000")
        if not 0 <= self.aec_warmup_s <= 30:
            raise ValueError("aec_warmup_s must be in [0, 30]")
        if (self.noise_suppression or self.auto_gain_control) and self.aec in ("numpy", "none"):
            raise ValueError("noise_suppression / auto_gain_control need aec = 'webrtc' or 'auto'")


@dataclass
class ModelsConfig:
    cache_dir: str | None = None     # same as OPENVOX_CACHE_DIR
    allow_download: bool = True      # False = same as OPENVOX_OFFLINE=1
    store_dir: str | None = None     # offline model store root
    verify_on_load: bool = False     # always enforced in sovereign mode
    max_memory_mb: int | None = None # LRU eviction budget for ModelManager
    trusted_keys: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_memory_mb is not None and self.max_memory_mb < 1:
            raise ValueError("max_memory_mb must be >= 1")


@dataclass
class ProfilesConfig:
    dir: str | None = None
    require_encryption: bool = False
    require_consent: bool = False


@dataclass
class DaemonConfig:
    socket_path: str | None = None
    tcp_host: str = "127.0.0.1"
    tcp_port: int = 8765
    allow_tcp: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.tcp_port <= 65535:
            raise ValueError("tcp_port must be in [1, 65535]")
        from openvox.core.policy import is_loopback_url
        if self.allow_tcp and not is_loopback_url(f"http://{self.tcp_host}:80"):
            raise ValueError(f"daemon tcp_host must be loopback, got {self.tcp_host!r}")


@dataclass
class LoggingConfig:
    transcripts: bool = False
    audit_path: str | None = None


def _section_types() -> dict[str, type]:
    # imported lazily: these modules live in the engine packages
    from openvox.stt.config import Config as STTConfig
    from openvox.tts.config import TTSConfig
    from openvox.clone.config import CloneConfig
    from openvox.enroll.config import EnrollConfig
    from openvox.enhance.config import EnhanceConfig
    from openvox.agent.config import AgentConfig
    return {
        "runtime": RuntimeConfig, "audio": AudioConfig, "models": ModelsConfig,
        "profiles": ProfilesConfig, "daemon": DaemonConfig, "logging": LoggingConfig,
        "stt": STTConfig, "tts": TTSConfig, "clone": CloneConfig,
        "enroll": EnrollConfig, "enhance": EnhanceConfig, "agent": AgentConfig,
    }


@dataclass
class OpenVoxConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    profiles: ProfilesConfig = field(default_factory=ProfilesConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    stt: Any = None
    tts: Any = None
    clone: Any = None
    enroll: Any = None
    enhance: Any = None
    agent: Any = None
    config_version: int = CONFIG_VERSION

    def __post_init__(self) -> None:
        for name, cls in _section_types().items():
            if getattr(self, name) is None:
                setattr(self, name, cls())
        self.validate()

    def validate(self) -> None:
        """Cross-section rules (each section validates its own ranges)."""
        if self.runtime.policy == "sovereign" and self.models.allow_download:
            raise ConfigError("runtime.policy = 'sovereign' requires models.allow_download = false")

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------- loading

def load_config(path: str | os.PathLike | None = None, *,
                env: Mapping[str, str] | None = None,
                overrides: Mapping[str, Mapping[str, Any]] | None = None) -> OpenVoxConfig:
    sections = _section_types()
    raw: dict[str, Any] = {}
    if path is not None:
        p = os.fspath(path)
        try:
            with open(p, "rb") as fh:
                raw = tomllib.load(fh)
        except FileNotFoundError as exc:
            raise ConfigError(f"config file not found: {p}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{p}: invalid TOML ({exc})") from exc
        raw = _migrate(raw, p)

    values: dict[str, dict[str, Any]] = {name: {} for name in sections}
    for name, table in raw.items():
        if name == "config_version":
            continue
        if name not in sections:
            raise ConfigError(f"unknown config section [{name}] (known: {sorted(sections)})")
        if not isinstance(table, dict):
            raise ConfigError(f"[{name}] must be a table")
        for key, value in table.items():
            values[name][key] = _coerce(name, key, value, sections[name], from_env=False)

    env = os.environ if env is None else env
    for name, cls in sections.items():
        for f in dataclasses.fields(cls):
            var = f"OPENVOX_{name.upper()}_{f.name.upper()}"
            if var in env:
                values[name][f.name] = _coerce(name, f.name, env[var], cls, from_env=True)

    for name, table in (overrides or {}).items():
        if name not in sections:
            raise ConfigError(f"unknown config section [{name}]")
        for key, value in table.items():
            values[name][key] = _coerce(name, key, value, sections[name], from_env=False)

    built = {}
    for name, cls in sections.items():
        try:
            built[name] = cls(**values[name])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"[{name}] {exc}") from exc
    return OpenVoxConfig(**built)


def _migrate(raw: dict, path: str) -> dict:
    version = raw.get("config_version")
    if version is None:
        top_scalars = {k: v for k, v in raw.items() if not isinstance(v, dict)}
        if top_scalars:
            # version 1: the STT-only file with keys at top level
            warnings.warn(f"{path}: config without config_version is treated as the "
                          "legacy STT-only format; move its keys under [stt] and add "
                          "config_version = 2", DeprecationWarning, stacklevel=3)
            tables = {k: v for k, v in raw.items() if isinstance(v, dict)}
            stt = dict(tables.get("stt", {}))
            stt.update(top_scalars)
            tables["stt"] = stt
            return tables
        return raw
    if not isinstance(version, int) or version < 1 or version > CONFIG_VERSION:
        raise ConfigError(f"{path}: unsupported config_version {version!r} "
                          f"(this OpenVox reads 1..{CONFIG_VERSION})")
    return raw


def _field_type(cls: type, key: str):
    hints = typing.get_type_hints(cls)
    return hints.get(key)


def _coerce(section: str, key: str, value: Any, cls: type, *, from_env: bool) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    if key not in names:
        raise ConfigError(f"unknown key {section}.{key} (known: {sorted(names)})")
    tp = _field_type(cls, key)
    try:
        return _convert(tp, value, from_env)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{section}.{key}={value!r}: {exc}") from exc


def _convert(tp, value, from_env: bool):
    args = typing.get_args(tp)
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        optional = type(None) in args
        inner = [a for a in args if a is not type(None)]
        if value is None or (optional and isinstance(value, str) and value.strip().lower() in _NONE):
            if optional:
                return None
            raise TypeError("may not be empty")
        last_exc = None
        for a in inner:
            try:
                return _convert(a, value, from_env)
            except (TypeError, ValueError) as exc:
                last_exc = exc
        raise last_exc or TypeError("no matching type")
    if origin is list:
        (item,) = args or (str,)
        if from_env and isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]
        if not isinstance(value, list):
            raise TypeError("expected a list")
        return [_convert(item, v, from_env) for v in value]
    if tp is bool:
        if isinstance(value, bool):
            return value
        if from_env and isinstance(value, str):
            v = value.strip().lower()
            if v in _TRUE:
                return True
            if v in _FALSE:
                return False
        raise TypeError("expected true/false")
    if tp is int:
        if isinstance(value, bool):
            raise TypeError("expected an integer")
        if isinstance(value, int):
            return value
        if from_env and isinstance(value, str):
            return int(value.strip())
        raise TypeError("expected an integer")
    if tp is float:
        if isinstance(value, bool):
            raise TypeError("expected a number")
        if isinstance(value, (int, float)):
            return float(value)
        if from_env and isinstance(value, str):
            return float(value.strip())
        raise TypeError("expected a number")
    if tp is str:
        if isinstance(value, str):
            return value
        if from_env:
            return str(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)          # e.g. input_device = 3
        raise TypeError("expected a string")
    return value
