from dataclasses import dataclass

_QUALITY_EVALS = {"fast": 15, "balanced": 40, "thorough": 100}


def evals_for_quality(quality: str) -> int:
    try:
        return _QUALITY_EVALS[quality]
    except KeyError:
        raise ValueError(
            f"unknown quality {quality!r}; choose from {sorted(_QUALITY_EVALS)}"
        ) from None


@dataclass
class EnrollConfig:
    device: str = "cuda"
    quality: str = "balanced"
    max_evals: int | None = None
    cpu_max_evals: int = 8
    max_seconds: float | None = 30.0
    probes: list[str] | None = None
    enhance_clips: bool = True
    min_clips: int = 1
    outlier_threshold: float = 0.6
    realizability_lambda: float = 0.05
    exaggeration: float = 0.5
    seed: int = 0
    accept_margin: float = 0.005
    min_rms: float = 0.01
    min_dur_s: float = 1.0
    max_clip_s: float = 12.0
    min_speech_ratio: float = 0.0
    max_clip_ratio: float = 0.1
    min_snr_db: float | None = None

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {self.device!r}")
        evals_for_quality(self.quality)          # raises on an unknown quality
        if self.max_evals is not None and self.max_evals < 1:
            raise ValueError("max_evals must be >= 1")
        if self.cpu_max_evals < 1:
            raise ValueError("cpu_max_evals must be >= 1")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")
        if self.min_clips < 1:
            raise ValueError("min_clips must be >= 1")
        if not -1.0 <= self.outlier_threshold <= 1.0:
            raise ValueError("outlier_threshold must be in [-1, 1]")
        if not 0.0 <= self.min_speech_ratio <= 1.0:
            raise ValueError("min_speech_ratio must be in [0, 1]")
        if not 0.0 <= self.max_clip_ratio <= 1.0:
            raise ValueError("max_clip_ratio must be in [0, 1]")
        for name in ("realizability_lambda", "accept_margin", "min_rms", "min_dur_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.max_clip_s <= self.min_dur_s:
            raise ValueError("max_clip_s must be greater than min_dur_s")
