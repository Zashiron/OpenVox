"""Unified configuration metadata, TOML serialization, saving, and validation helpers."""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import typing
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from platformdirs import user_config_dir

from openvox._paths import secure_chmod
from openvox.core.config import OpenVoxConfig, _coerce, _section_types, load_config
from openvox.core.errors import ConfigError


@dataclass(frozen=True)
class FieldMeta:
    choices: tuple[str, ...] | None = None
    min_val: float | None = None
    max_val: float | None = None
    description: str = ""


_SECTION_DOCS: dict[str, str] = {
    "runtime": "Global runtime execution policy.",
    "audio": "Audio hardware, capture bus, and full-duplex echo cancellation.",
    "models": "Model cache, offline store, memory budget, and trusted signing keys.",
    "profiles": "Managed .ovx voice profile directory and security requirements.",
    "daemon": "Headless IPC daemon socket and loopback TCP settings.",
    "logging": "Privacy-preserving logging and security audit trail settings.",
    "stt": "Speech-to-text model, VAD, pre/post-roll, and streaming settings.",
    "tts": "Text-to-speech voice, speed, normalization, and playback queue settings.",
    "clone": "Zero-shot voice cloning backend parameters.",
    "enroll": "Multi-clip voice enrollment optimization and quality gates.",
    "enhance": "Speech denoising and bandwidth-extension parameters.",
    "agent": "Voice agent barge-in, conversation history, and error handling.",
}

_FIELD_META: dict[str, FieldMeta] = {
    "runtime.policy": FieldMeta(choices=("development", "sovereign"),
                                description="Execution security policy ('sovereign' disables downloads and locks config)."),
    "audio.input_device": FieldMeta(description="Input device index or substring; empty for system default."),
    "audio.output_device": FieldMeta(description="Output device index or substring; empty for system default."),
    "audio.capture_rate": FieldMeta(choices=("8000", "16000", "22050", "24000", "32000", "44100", "48000"),
                                    description="Capture sample rate in Hz."),
    "audio.frame_ms": FieldMeta(min_val=10, max_val=100, description="Capture frame duration in milliseconds."),
    "audio.capture_buffer_s": FieldMeta(min_val=0.5, description="Capture-bus ring buffer history in seconds."),
    "audio.reader_lag_s": FieldMeta(min_val=0.1, description="Max reader lag before skipping ahead."),
    "audio.aec": FieldMeta(choices=("auto", "webrtc", "hybrid", "numpy", "none"),
                           description="Acoustic echo cancellation backend."),
    "audio.aec_warmup_s": FieldMeta(min_val=0, max_val=30, description="Initial playback mute window while AEC learns."),
    "audio.noise_suppression": FieldMeta(description="Enable WebRTC noise suppression."),
    "audio.auto_gain_control": FieldMeta(description="Enable WebRTC automatic gain control."),
    "audio.reconnect": FieldMeta(description="Automatically reopen microphone on hot-plug/disconnect."),

    "models.cache_dir": FieldMeta(description="Override cache root directory (OPENVOX_CACHE_DIR)."),
    "models.allow_download": FieldMeta(description="Allow downloading missing models; false in sovereign mode."),
    "models.store_dir": FieldMeta(description="Directory for provisioned offline model store."),
    "models.verify_on_load": FieldMeta(description="Verify full SHA-256 checksums before loading models."),
    "models.max_memory_mb": FieldMeta(min_val=1, description="Optional memory budget (MB) for LRU model eviction."),
    "models.trusted_keys": FieldMeta(description="Trusted Ed25519 public keys for .ovxbundle verification."),

    "profiles.dir": FieldMeta(description="Managed .ovx profile storage directory."),
    "profiles.require_encryption": FieldMeta(description="Require AES-GCM encrypted v3 profiles."),
    "profiles.require_consent": FieldMeta(description="Require subject consent metadata on v3 profiles."),

    "daemon.socket_path": FieldMeta(description="Unix domain socket path for headless daemon."),
    "daemon.tcp_host": FieldMeta(description="Loopback bind host when TCP IPC is enabled."),
    "daemon.tcp_port": FieldMeta(min_val=1, max_val=65535, description="Loopback TCP port for daemon."),
    "daemon.allow_tcp": FieldMeta(description="Allow loopback TCP IPC listener."),

    "logging.transcripts": FieldMeta(description="Allow logging transcript text at DEBUG level."),
    "logging.audit_path": FieldMeta(description="Path to append-only JSONL security audit log."),

    "stt.device": FieldMeta(choices=("auto", "cuda", "cpu"), description="Compute device for Whisper."),
    "stt.compute_type": FieldMeta(choices=("auto", "int8", "int8_float32", "int8_float16", "float16", "bfloat16", "float32"),
                                  description="Whisper precision ('auto' picks per device/tuning)."),
    "stt.precision_goal": FieldMeta(choices=("speed", "balanced", "accuracy"), description="Precision trade-off goal."),
    "stt.precision_autotune": FieldMeta(choices=("off", "gpu", "always"), description="When to benchmark precisions."),
    "stt.model": FieldMeta(choices=("tiny", "base", "small", "distil-large-v3", "large-v3"),
                           description="Whisper model alias or Hugging Face repo id."),
    "stt.language": FieldMeta(description="BCP-47 language code (e.g. 'en') or empty/auto to auto-detect."),
    "stt.sample_rate": FieldMeta(min_val=8000, max_val=48000, description="STT input sample rate in Hz."),
    "stt.vad_threshold": FieldMeta(min_val=0.01, max_val=0.99, description="Silero VAD speech probability threshold."),
    "stt.min_silence_ms": FieldMeta(min_val=1, description="Trailing silence duration to finalize an utterance."),
    "stt.min_speech_ms": FieldMeta(min_val=1, description="Minimum speech duration to accept (filters blips)."),
    "stt.window_interval_ms": FieldMeta(min_val=1, description="Interval between partial transcription passes."),
    "stt.partial_window_s": FieldMeta(min_val=0.1, description="Trailing audio window for partial hypotheses."),
    "stt.pre_roll_ms": FieldMeta(min_val=0, description="Audio retained before VAD onset."),
    "stt.post_roll_ms": FieldMeta(min_val=0, description="Trailing silence retained after speech ends."),
    "stt.mic_queue_s": FieldMeta(min_val=0.1, description="Bounded microphone queue length in seconds."),
    "stt.max_utterance_s": FieldMeta(min_val=1.0, description="Maximum utterance length before forced finalization."),
    "stt.hotwords": FieldMeta(description="Optional comma/space separated vocabulary biasing hints."),
    "stt.initial_prompt": FieldMeta(description="Optional conditioning prompt for technical terms."),
    "stt.diarize": FieldMeta(description="Label each final transcript with its speaker."),
    "stt.diarize_threshold": FieldMeta(min_val=0.0, max_val=1.0,
                                       description="Cosine similarity to join a known speaker."),
    "stt.max_speakers": FieldMeta(min_val=1, description="Upper bound on distinct speakers."),

    "tts.device": FieldMeta(choices=("auto", "cuda", "cpu"), description="Compute device for TTS."),
    "tts.voice": FieldMeta(description="Built-in Kokoro voice name, .ovx path, or managed profile id."),
    "tts.speed": FieldMeta(min_val=0.25, max_val=4.0, description="Speech synthesis speed multiplier."),
    "tts.sample_rate": FieldMeta(min_val=8000, max_val=48000, description="Output audio sample rate in Hz."),
    "tts.segment_max_chars": FieldMeta(min_val=20, description="Maximum characters per synthesized segment."),
    "tts.stream_queue_size": FieldMeta(min_val=1, description="Buffered audio chunks during streaming playback."),
    "tts.language": FieldMeta(description="Explicit language override (auto-inferred from voice when unset)."),
    "tts.normalize_text": FieldMeta(description="Expand numbers, dates, times, units, and currencies."),
    "tts.normalize_loudness": FieldMeta(description="Level output chunks toward target_dbfs."),
    "tts.target_dbfs": FieldMeta(min_val=-60.0, max_val=-1.0, description="Target RMS loudness in dBFS."),
    "tts.lexicon_path": FieldMeta(description="Optional JSON pronunciation lexicon path."),

    "clone.device": FieldMeta(choices=("auto", "cuda", "cpu"), description="Compute device for Chatterbox cloning."),
    "clone.exaggeration": FieldMeta(min_val=0.0, max_val=2.0, description="Expressive exaggeration factor."),
    "clone.cfg": FieldMeta(min_val=0.0, max_val=1.0, description="Classifier-free guidance weight."),
    "clone.enhance": FieldMeta(description="Auto-enhance reference clip before cloning."),

    "enroll.device": FieldMeta(choices=("auto", "cuda", "cpu"), description="Compute device for enrollment."),
    "enroll.quality": FieldMeta(choices=("fast", "balanced", "thorough"), description="Optimization search budget preset."),
    "enroll.max_evals": FieldMeta(min_val=1, description="Explicit evaluation budget override."),
    "enroll.cpu_max_evals": FieldMeta(min_val=1, description="Evaluation cap for CPU Stage B search."),
    "enroll.max_seconds": FieldMeta(min_val=0.1, description="Time budget in seconds for Stage B search."),
    "enroll.probes": FieldMeta(description="Probe sentences used to score speaker similarity."),
    "enroll.enhance_clips": FieldMeta(description="Enhance enrollment clips prior to scoring."),
    "enroll.min_clips": FieldMeta(min_val=1, description="Minimum usable clips required."),
    "enroll.outlier_threshold": FieldMeta(min_val=-1.0, max_val=1.0, description="Outlier cosine similarity cutoff."),
    "enroll.realizability_lambda": FieldMeta(min_val=0.0, description="Penalty weight keeping embedding near clips."),
    "enroll.exaggeration": FieldMeta(min_val=0.0, max_val=2.0, description="Enrollment conditioning exaggeration."),
    "enroll.seed": FieldMeta(description="Deterministic RNG seed for probe generation."),
    "enroll.accept_margin": FieldMeta(min_val=0.0, description="Minimum score gain required to accept Stage B."),
    "enroll.min_rms": FieldMeta(min_val=0.0, description="Minimum RMS energy gate for usable clips."),
    "enroll.min_dur_s": FieldMeta(min_val=0.0, description="Minimum clip duration in seconds."),
    "enroll.max_clip_s": FieldMeta(min_val=1.0, description="Maximum segment window in seconds."),
    "enroll.min_speech_ratio": FieldMeta(min_val=0.0, max_val=1.0, description="Minimum speech activity ratio."),
    "enroll.max_clip_ratio": FieldMeta(min_val=0.0, max_val=1.0, description="Maximum allowed clipped sample ratio."),
    "enroll.min_snr_db": FieldMeta(description="Optional minimum estimated SNR (dB) gate."),

    "enhance.device": FieldMeta(choices=("auto", "cuda", "cpu"), description="Compute device for speech enhancement."),
    "enhance.nfe": FieldMeta(min_val=1, max_val=256, description="Number of diffusion function evaluations."),
    "enhance.solver": FieldMeta(choices=("midpoint", "rk4", "euler"), description="ODE solver for enhancement."),
    "enhance.lambd": FieldMeta(min_val=0.0, max_val=1.0, description="Denoise strength lambda."),
    "enhance.tau": FieldMeta(min_val=0.0, max_val=1.0, description="CFM temperature parameter tau."),
    "enhance.denoise_only": FieldMeta(description="Run denoiser only without bandwidth extension."),
    "enhance.isolated": FieldMeta(description="Run resemble-enhance in an isolated child process."),
    "enhance.only_if_better": FieldMeta(description="Keep original audio if enhancement lowers SNR."),

    "agent.barge_in": FieldMeta(description="Allow user speech to interrupt agent playback."),
    "agent.barge_in_debounce_s": FieldMeta(min_val=0.0, description="Continuous speech needed to trigger barge-in."),
    "agent.barge_in_final_timeout_s": FieldMeta(min_val=0.0, description="Timeout waiting for interrupting final transcript."),
    "agent.history_max_turns": FieldMeta(min_val=1, description="Maximum conversation turns retained in history."),
    "agent.history_max_chars": FieldMeta(min_val=1, description="Optional total character budget for history."),
    "agent.greeting": FieldMeta(description="Optional spoken greeting when agent starts."),
    "agent.stop_phrase": FieldMeta(description="Spoken phrase that exits the agent loop."),
    "agent.on_error": FieldMeta(choices=("continue", "raise"), description="Behavior when a turn fails."),
}


def default_config_path() -> str:
    """Return the default user configuration TOML path."""
    env_p = os.environ.get("OPENVOX_CONFIG_PATH")
    if env_p:
        return os.path.abspath(env_p)
    local = os.path.abspath("openvox.toml")
    if os.path.isfile(local):
        return local
    return os.path.join(user_config_dir("openvox"), "openvox.toml")


def resolve_existing_config_path(path: str | os.PathLike | None = None) -> str | None:
    if path is not None:
        return os.fspath(path)
    env_p = os.environ.get("OPENVOX_CONFIG_PATH")
    if env_p and os.path.isfile(env_p):
        return os.path.abspath(env_p)
    local = os.path.abspath("openvox.toml")
    if os.path.isfile(local):
        return local
    user_p = os.path.join(user_config_dir("openvox"), "openvox.toml")
    if os.path.isfile(user_p):
        return user_p
    return None


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def to_toml(cfg: OpenVoxConfig) -> str:
    """Serialize an ``OpenVoxConfig`` to versioned TOML."""
    d = cfg.as_dict()
    defaults = OpenVoxConfig().as_dict()
    lines = [f"config_version = {d.pop('config_version')}", ""]
    for section, table in d.items():
        lines.append(f"[{section}]")
        def_table = defaults.get(section, {})
        for key, value in table.items():
            if value is None:
                if def_table.get(key) is not None:
                    lines.append(f'{key} = "none"')
                else:
                    lines.append(f"# {key} =            (unset)")
            else:
                lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines)


def save_config(cfg: OpenVoxConfig, path: str | os.PathLike | None = None) -> str:
    """Validate and atomically write ``cfg`` as TOML to ``path``."""
    cfg.validate()
    dest = os.path.abspath(os.fspath(path) if path is not None else default_config_path())
    parent = os.path.dirname(dest) or "."
    os.makedirs(parent, exist_ok=True)
    text = to_toml(cfg)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dest) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, dest)
        if cfg.runtime.policy == "sovereign":
            secure_chmod(dest, 0o600)
        return dest
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _type_info(tp: Any) -> tuple[str, bool]:
    args = typing.get_args(tp)
    origin = typing.get_origin(tp)
    nullable = False
    inner = tp
    if origin in (typing.Union, types.UnionType):
        nullable = type(None) in args
        non_none = [a for a in args if a is not type(None)]
        inner = non_none[0] if non_none else str
        origin = typing.get_origin(inner)
    if origin is list:
        return "list", nullable
    if inner is bool:
        return "bool", nullable
    if inner is int:
        return "int", nullable
    if inner is float:
        return "float", nullable
    return "str", nullable


def update_config(cfg: OpenVoxConfig, updates: Mapping[str, Mapping[str, Any]]) -> OpenVoxConfig:
    """Apply nested section/key updates onto a copy of ``cfg`` and validate."""
    sections = _section_types()
    merged = cfg.as_dict()
    merged.pop("config_version", None)
    for sec, table in updates.items():
        if sec not in sections:
            raise ConfigError(f"unknown config section [{sec}]")
        if not isinstance(table, Mapping):
            raise ConfigError(f"[{sec}] must be an object")
        for key, raw_val in table.items():
            # Allow string coercion from CLI/UI inputs cleanly
            from_env = isinstance(raw_val, str)
            coerced = _coerce(sec, key, raw_val, sections[sec], from_env=from_env)
            merged[sec][key] = coerced

    built = {}
    for sec, cls in sections.items():
        try:
            built[sec] = cls(**merged[sec])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"[{sec}] {exc}") from exc
    return OpenVoxConfig(**built)


def set_config_value(cfg: OpenVoxConfig, dotted_key: str, raw_value: Any) -> OpenVoxConfig:
    """Return a validated copy of ``cfg`` with ``section.key`` set to ``raw_value``."""
    if "." not in dotted_key:
        raise ConfigError(f"expected 'section.key', got {dotted_key!r}")
    section, _, key = dotted_key.partition(".")
    return update_config(cfg, {section: {key: raw_value}})


def get_config_value(cfg: OpenVoxConfig, dotted_key: str) -> Any:
    if "." not in dotted_key:
        raise ConfigError(f"expected 'section.key', got {dotted_key!r}")
    section, _, key = dotted_key.partition(".")
    sections = _section_types()
    if section not in sections:
        raise ConfigError(f"unknown config section [{section}]")
    sec_obj = getattr(cfg, section)
    if not hasattr(sec_obj, key):
        raise ConfigError(f"unknown key {dotted_key}")
    return getattr(sec_obj, key)


def diff_config(cfg: OpenVoxConfig, baseline: OpenVoxConfig | None = None) -> dict[str, tuple[Any, Any]]:
    """Return ``{section.key: (default_val, current_val)}`` for all modified settings."""
    base = baseline if baseline is not None else OpenVoxConfig()
    b_dict = base.as_dict()
    c_dict = cfg.as_dict()
    diffs: dict[str, tuple[Any, Any]] = {}
    for sec in _section_types():
        for k, cur in c_dict[sec].items():
            default_v = b_dict[sec][k]
            if cur != default_v:
                diffs[f"{sec}.{k}"] = (default_v, cur)
    return diffs


def describe_schema(cfg: OpenVoxConfig | None = None) -> list[dict[str, Any]]:
    """Return full section & field metadata with defaults and current values."""
    current = cfg if cfg is not None else OpenVoxConfig()
    defaults = OpenVoxConfig()
    sections = _section_types()
    out: list[dict[str, Any]] = []
    for sec_name, cls in sections.items():
        hints = typing.get_type_hints(cls)
        cur_obj = getattr(current, sec_name)
        def_obj = getattr(defaults, sec_name)
        fields_out: list[dict[str, Any]] = []
        for f in dataclasses.fields(cls):
            dotted = f"{sec_name}.{f.name}"
            meta = _FIELD_META.get(dotted, FieldMeta())
            kind, nullable = _type_info(hints.get(f.name, str))
            fields_out.append({
                "key": f.name,
                "path": dotted,
                "type": kind,
                "nullable": nullable,
                "value": getattr(cur_obj, f.name),
                "default": getattr(def_obj, f.name),
                "choices": list(meta.choices) if meta.choices else None,
                "min": meta.min_val,
                "max": meta.max_val,
                "description": meta.description,
            })
        out.append({
            "section": sec_name,
            "description": _SECTION_DOCS.get(sec_name, ""),
            "fields": fields_out,
        })
    return out


def load_or_default(path: str | os.PathLike | None = None) -> tuple[OpenVoxConfig, str]:
    """Load config from ``path`` (or default path if it exists), else defaults."""
    target = os.path.abspath(os.fspath(path) if path is not None else default_config_path())
    if os.path.isfile(target):
        return load_config(target), target
    return load_config(None), target
