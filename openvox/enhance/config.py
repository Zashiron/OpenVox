from dataclasses import dataclass

@dataclass
class EnhanceConfig:
    device: str = "cuda"
    nfe: int = 64
    solver: str = "midpoint"
    lambd: float = 0.9
    tau: float = 0.5
    denoise_only: bool = False
    isolated: bool = True
    only_if_better: bool = False

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {self.device!r}")
        if not 1 <= self.nfe <= 256:
            raise ValueError("nfe must be in [1, 256]")
        if self.solver not in ("midpoint", "rk4", "euler"):
            raise ValueError("solver must be 'midpoint', 'rk4' or 'euler'")
        if not 0.0 <= self.lambd <= 1.0 or not 0.0 <= self.tau <= 1.0:
            raise ValueError("lambd and tau must be in [0, 1]")
