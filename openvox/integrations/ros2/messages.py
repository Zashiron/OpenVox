"""ROS 2 message/action/service schemas and IDL definitions (openvox_msgs)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WordTimingMsg:
    word: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True)
class TranscriptMsg:
    utterance_id: str
    text: str
    is_partial: bool
    start: float = 0.0
    end: float = 0.0
    language: str = ""
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    words: list[WordTimingMsg] = field(default_factory=list)
    speaker: str = ""


@dataclass(frozen=True)
class SpeakGoal:
    text: str
    voice: str = ""
    speed: float = 1.0


@dataclass(frozen=True)
class SpeakFeedback:
    state: str
    spoken_text: str


@dataclass(frozen=True)
class SpeakResult:
    completed: bool
    cancelled: bool
    spoken_text: str
    error: str = ""


@dataclass(frozen=True)
class AudioBufferMsg:
    sample_rate: int
    channels: int
    encoding: str
    data: bytes


@dataclass(frozen=True)
class DiagnosticStatusMsg:
    name: str
    level: int        # 0=OK, 1=WARN, 2=ERROR, 3=STALE
    message: str
    values: dict[str, str] = field(default_factory=dict)


MSG_DEFINITIONS: dict[str, str] = {
    "msg/WordTiming.msg": (
        "string word\n"
        "float64 start\n"
        "float64 end\n"
        "float32 probability\n"
    ),
    "msg/Transcript.msg": (
        "std_msgs/Header header\n"
        "string utterance_id\n"
        "string text\n"
        "bool is_partial\n"
        "float64 start\n"
        "float64 end\n"
        "string language\n"
        "float32 avg_logprob\n"
        "float32 no_speech_prob\n"
        "WordTiming[] words\n"
        "string speaker\n"
    ),
    "msg/AgentState.msg": (
        "std_msgs/Header header\n"
        "string old_state\n"
        "string new_state\n"
        "string reason\n"
    ),
    "msg/AudioBuffer.msg": (
        "std_msgs/Header header\n"
        "uint32 sample_rate\n"
        "uint16 channels\n"
        "string encoding\n"
        "uint8[] data\n"
    ),
    "action/Speak.action": (
        "string text\n"
        "string voice\n"
        "float32 speed\n"
        "---\n"
        "bool completed\n"
        "bool cancelled\n"
        "string spoken_text\n"
        "string error\n"
        "---\n"
        "string state\n"
        "string spoken_text\n"
    ),
}
