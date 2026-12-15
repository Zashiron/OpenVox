from dataclasses import dataclass

@dataclass
class CloneConfig:
    device: str = "cuda"
    exaggeration: float = 0.5
    cfg: float = 0.5
    enhance: bool = True

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {self.device!r}")
        if not 0.0 <= self.exaggeration <= 2.0:
            raise ValueError("exaggeration must be in [0, 2]")
        if not 0.0 <= self.cfg <= 1.0:
            raise ValueError("cfg must be in [0, 1]")
