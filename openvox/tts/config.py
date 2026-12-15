from dataclasses import dataclass

@dataclass
class TTSConfig:
    device: str = "auto"          # "auto" = CUDA provider when onnxruntime has it
    voice: str = "af_heart"
    speed: float = 1.0
    sample_rate: int = 24000  # Kokoro's fixed 24 kHz output; informational only, not used to reconfigure the model
    segment_max_chars: int = 160   # soft cap; the splitter breaks longer segments
    stream_queue_size: int = 8     # streaming playback buffer depth (chunks)
    language: str | None = None
    normalize_text: bool = True
    normalize_loudness: bool = False
    target_dbfs: float = -20.0
    lexicon_path: str | None = None

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {self.device!r}")
        if not 0.25 <= self.speed <= 4.0:
            raise ValueError("speed must be in [0.25, 4.0]")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if self.segment_max_chars < 20:
            raise ValueError("segment_max_chars must be >= 20")
        if self.stream_queue_size < 1:
            raise ValueError("stream_queue_size must be >= 1")
        if not -60.0 <= self.target_dbfs <= -1.0:
            raise ValueError("target_dbfs must be in [-60.0, -1.0]")
