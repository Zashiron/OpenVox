import numpy as np
import pytest

from openvox.core.cancel import CancelToken
from openvox.core.errors import CancelledError
from openvox.stt import STTEngine, FinalResult, WordTiming
from openvox.stt.commands import CommandRecognizer, CommandSpec
from openvox.stt.config import Config
from openvox.stt.engine.backend import BackendResult, StreamingBackend
from openvox.stt.engine.transcriber import StreamingTranscriber


class _V2Backend(StreamingBackend):
    def __init__(self):
        self.calls = []

    def capabilities(self):
        return {"sample_rates": [16000], "languages": ["en", "fr"],
                "word_timestamps": True, "language_detection": True,
                "hotwords": True, "cancellation": True}

    def transcribe(self, audio, sample_rate, language, word_timestamps, *,
                   cancel=None, hotwords=None, initial_prompt=None):
        if cancel is not None:
            cancel.raise_if_cancelled()
        self.calls.append({"hotwords": hotwords, "prompt": initial_prompt, "len": len(audio)})
        return BackendResult(
            text="hello robot",
            words=[WordTiming("hello", 0.0, 0.2, 0.9), WordTiming("robot", 0.2, 0.5, 0.85)],
            language="en",
            avg_logprob=-0.12,
            no_speech_prob=0.03,
        )


class _AlwaysSpeechVAD:
    def is_speech(self, frame): return True
    def reset(self): pass


class _ListSource:
    def __init__(self, frames): self._frames = frames
    def frames(self): return iter(self._frames)
    def close(self): pass


def test_stt_v2_metadata_hotwords_and_max_utterance():
    backend = _V2Backend()
    cfg = Config(
        sample_rate=16000, window_interval_ms=64, min_silence_ms=64,
        min_speech_ms=32, max_utterance_s=0.128, hotwords="robot", initial_prompt="Zashiron",
        language=None,
    )
    frame = np.zeros(512, dtype=np.float32)  # 32ms -> 4 frames = 128ms
    tr = StreamingTranscriber(backend, _AlwaysSpeechVAD(), cfg)
    events = list(tr.run(_ListSource([frame] * 8)))
    finals = [e for e in events if isinstance(e, FinalResult)]
    assert len(finals) >= 2  # forced finalization due to max_utterance_s
    assert finals[0].language == "en"
    assert finals[0].avg_logprob == pytest.approx(-0.12)
    assert finals[0].no_speech_prob == pytest.approx(0.03)
    assert finals[0].utterance_id
    assert any(c["hotwords"] == "robot" and c["prompt"] == "Zashiron" for c in backend.calls)


def test_stt_cancellation_token_stops_stream():
    tok = CancelToken()
    tok.cancel("stop now")
    eng = STTEngine(model="tiny", device="cpu", backend=_V2Backend(), vad=_AlwaysSpeechVAD())
    assert eng.capabilities()["hotwords"] is True
    frame = np.zeros(512, dtype=np.float32)
    assert list(eng.stream(source=_ListSource([frame] * 4), cancel=tok)) == []
    with pytest.raises(CancelledError):
        eng.transcribe_file("tests/stt/fixtures/hello_world.wav", cancel=tok)


def test_command_recognizer_never_authorizes_and_checks_confidence():
    rec = CommandRecognizer([
        CommandSpec("halt", ("stop robot", "emergency stop"), min_confidence=0.8),
        CommandSpec("arm", ("arm system",), min_confidence=0.7, require_confirmation=True),
    ])
    m_ok = rec.match(FinalResult("Stop robot!", words=[WordTiming("Stop", 0, 0.1, 0.95),
                                                       WordTiming("robot", 0.1, 0.2, 0.92)]))
    assert m_ok.status == "command" and m_ok.command_id == "halt" and m_ok.authorized is False

    m_confirm = rec.match(FinalResult("arm system", words=[WordTiming("arm", 0, 0.1, 0.95),
                                                           WordTiming("system", 0.1, 0.2, 0.95)]))
    assert m_confirm.status == "needs_confirmation" and m_confirm.requires_confirmation is True

    m_low = rec.match(FinalResult("stop robot", words=[WordTiming("stop", 0, 0.1, 0.2),
                                                       WordTiming("robot", 0.1, 0.2, 0.2)]))
    assert m_low.status == "uncertain"

    m_chat = rec.match(FinalResult("what is the weather today"))
    assert m_chat.status == "conversation" and m_chat.command_id is None
