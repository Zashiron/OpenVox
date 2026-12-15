from dataclasses import dataclass


@dataclass
class AgentConfig:
    barge_in: bool = True
    barge_in_debounce_s: float = 0.3      # continuous speech needed before cutting playback
    barge_in_final_timeout_s: float = 3.0  # how long to wait for the interrupting utterance
    history_max_turns: int = 12
    history_max_chars: int | None = None
    greeting: str | None = None
    stop_phrase: str | None = None
    on_error: str = "continue"   # "continue" or "raise"

    def __post_init__(self) -> None:
        if self.on_error not in ("continue", "raise"):
            raise ValueError(f"on_error must be 'continue' or 'raise', got {self.on_error!r}")
        if self.barge_in_debounce_s < 0:
            raise ValueError("barge_in_debounce_s must be >= 0")
        if self.barge_in_final_timeout_s < 0:
            raise ValueError("barge_in_final_timeout_s must be >= 0")
        if self.history_max_turns < 1:
            raise ValueError("history_max_turns must be >= 1")
        if self.history_max_chars is not None and self.history_max_chars < 1:
            raise ValueError("history_max_chars must be >= 1")
