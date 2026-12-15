from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import inspect
from typing import Any

import numpy as np

from openvox.stt.events import WordTiming


@dataclass(frozen=True)
class BackendResult:
    text: str
    words: list[WordTiming] = field(default_factory=list)
    language: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class StreamingBackend(ABC):
    def capabilities(self) -> dict[str, Any]:
        """Declare supported rates, languages, and optional features."""
        return {
            "sample_rates": [16000],
            "languages": ["en"],
            "word_timestamps": True,
            "language_detection": False,
            "hotwords": False,
            "cancellation": False,
        }

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        language: str | None,
        word_timestamps: bool,
    ) -> BackendResult:
        """Transcribe a mono float32 audio buffer."""
        raise NotImplementedError


def invoke_transcribe(
    backend: StreamingBackend,
    audio: np.ndarray,
    sample_rate: int,
    language: str | None,
    word_timestamps: bool,
    *,
    cancel=None,
    hotwords: str | None = None,
    initial_prompt: str | None = None,
) -> BackendResult:
    """Call ``backend.transcribe`` passing optional v2 kwargs only if accepted."""
    if cancel is not None:
        cancel.raise_if_cancelled()
    try:
        sig = inspect.signature(backend.transcribe)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, has_varkw = {}, False
    kwargs: dict[str, Any] = {}
    if cancel is not None and (has_varkw or "cancel" in params):
        kwargs["cancel"] = cancel
    if hotwords and (has_varkw or "hotwords" in params):
        kwargs["hotwords"] = hotwords
    if initial_prompt and (has_varkw or "initial_prompt" in params):
        kwargs["initial_prompt"] = initial_prompt
    return backend.transcribe(audio, sample_rate, language, word_timestamps, **kwargs)
