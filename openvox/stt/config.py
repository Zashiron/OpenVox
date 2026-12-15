import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


@dataclass
class Config:
    device: str = "auto"          # "auto" = GPU when usable, else CPU
    compute_type: str = "auto"    # "auto" = per device: int8 on CPU, float16 on GPU
    precision_goal: str = "speed" # "balanced" = unquantized floats; "accuracy" = float32
    precision_autotune: str = "gpu"  # measure precisions once per GPU+model ("off", "always")
    model: str = "distil-large-v3"
    # Language code, or None / "auto" to let the model detect it.
    language: str | None = "en"
    sample_rate: int = 16000
    vad_threshold: float = 0.5
    min_silence_ms: int = 500
    min_speech_ms: int = 200
    window_interval_ms: int = 500
    # Cap on how much trailing audio a PARTIAL pass re-transcribes. Bounds the
    # per-window cost so long utterances stay real-time (the final pass still
    # uses the full utterance for an accurate, complete result).
    partial_window_s: float = 10.0
    # Audio kept from BEFORE VAD fires, so soft onsets (initial consonants,
    # quiet first words) that the detector needs time to recognise are not
    # cut off.
    pre_roll_ms: int = 300
    # Trailing silence kept AFTER speech ends, so word endings and final
    # consonants survive. Effectively capped at min_silence_ms (only that much
    # trailing audio exists when an utterance closes).
    post_roll_ms: int = 200
    # Bound on the microphone queue; older audio is dropped (and counted) if
    # processing falls further behind than this.
    mic_queue_s: float = 5.0
    # Maximum single utterance duration before forcing finalization (bounds
    # memory and final-pass latency on continuous speech).
    max_utterance_s: float = 30.0
    # Optional vocabulary biasing (supported by Faster-Whisper).
    hotwords: str | None = None
    initial_prompt: str | None = None
    # Speaker labels on finals (Chatterbox's MIT speaker encoder; one label per
    # utterance). 0.80 cosine: no speaker was split in calibration.
    diarize: bool = False
    diarize_threshold: float = 0.80
    max_speakers: int = 8

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ValueError if any setting is out of range or inconsistent."""
        if self.precision_goal not in ("speed", "balanced", "accuracy"):
            raise ValueError("precision_goal must be 'speed', 'balanced' or 'accuracy'")
        if self.precision_autotune not in ("off", "gpu", "always"):
            raise ValueError("precision_autotune must be 'off', 'gpu' or 'always'")
        if isinstance(self.language, str) and self.language.strip().lower() in ("", "auto"):
            self.language = None
        if self.device not in ("cuda", "cpu", "auto"):
            raise ValueError(f"device must be 'cuda', 'cpu' or 'auto', got {self.device!r}")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if not 0.0 < self.vad_threshold < 1.0:
            raise ValueError("vad_threshold must be in (0, 1)")
        if not 0.0 < self.diarize_threshold < 1.0:
            raise ValueError("diarize_threshold must be in (0, 1)")
        if self.max_speakers < 1:
            raise ValueError("max_speakers must be >= 1")
        for name in ("min_silence_ms", "min_speech_ms", "window_interval_ms"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("pre_roll_ms", "post_roll_ms"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.partial_window_s <= 0:
            raise ValueError("partial_window_s must be > 0")
        if self.mic_queue_s <= 0:
            raise ValueError("mic_queue_s must be > 0")
        if self.max_utterance_s <= 0:
            raise ValueError("max_utterance_s must be > 0")

    @classmethod
    def load(cls, path: str | None = None,
             env: Mapping[str, str] | None = None) -> "Config":
        values: dict[str, Any] = {}
        if path and os.path.exists(path):
            with open(path, "rb") as fh:
                values.update(tomllib.load(fh))
        env = os.environ if env is None else env
        type_map = {f.name: f.type for f in fields(cls)}
        unknown = sorted(k for k in values if k not in type_map)
        if unknown:
            raise ValueError(f"unknown STT config key(s) in {path}: {unknown}")
        for f in fields(cls):
            key = f"OPENVOX_STT_{f.name.upper()}"
            if key in env:
                values[f.name] = env[key]
        coerced = {k: cls._coerce(k, v, type_map) for k, v in values.items()}
        return cls(**coerced)

    @staticmethod
    def _coerce(name: str, value: Any, type_map: dict[str, Any]) -> Any:
        t = type_map[name]
        try:
            if t is int or t == "int":
                return int(value)
            if t is float or t == "float":
                return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"STT config {name}={value!r} is not a valid {t}") from exc
        if value is None:
            return None
        return str(value)
