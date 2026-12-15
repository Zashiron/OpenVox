from dataclasses import dataclass, field

@dataclass(frozen=True)
class WordTiming:
    word: str
    start: float
    end: float
    probability: float
    speaker: str | None = None     # set when [stt] diarize is on

@dataclass(frozen=True)
class PartialResult:
    text: str
    committed_prefix: str
    volatile_tail: str
    utterance_id: str = ""
    t_audio_end: float = 0.0

    @property
    def is_partial(self) -> bool:
        return True

@dataclass(frozen=True)
class FinalResult:
    text: str
    words: list[WordTiming] = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0
    utterance_id: str = ""
    language: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    speaker: str | None = None     # set when [stt] diarize is on

    @property
    def is_partial(self) -> bool:
        return False
