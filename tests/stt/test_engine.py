import wave

import numpy as np
import pytest

import openvox.stt
from openvox.stt import STTEngine, FileSource, FinalResult, PartialResult, WordTiming
from openvox.stt.engine.backend import StreamingBackend, BackendResult


@pytest.mark.integration  # uses the real tiny backend + VAD
def test_stream_over_file_yields_final():
    engine = STTEngine(model="tiny", device="cpu", language="en")
    events = list(engine.stream(source=FileSource("tests/stt/fixtures/hello_world.wav")))
    finals = [e for e in events if isinstance(e, FinalResult)]
    assert len(finals) >= 1
    joined = " ".join(f.text.lower() for f in finals)
    assert "hello" in joined and "world" in joined

@pytest.mark.integration  # uses the real tiny backend + VAD
def test_transcribe_file_batch():
    engine = STTEngine(model="tiny", device="cpu", language="en")
    result = engine.transcribe_file("tests/stt/fixtures/hello_world.wav")
    assert isinstance(result, FinalResult)
    assert "hello" in result.text.lower()


class _UnreachableBackend(StreamingBackend):
    """Stub backend used so STTEngine can be constructed without loading a
    real model."""
    def transcribe(self, audio, sample_rate, language, word_timestamps):
        raise AssertionError(
            "backend.transcribe() should not be reached for a corrupt file")


class _EchoRateBackend(StreamingBackend):
    def __init__(self):
        self.seen_rates = []
        self.seen_lens = []

    def transcribe(self, audio, sample_rate, language, word_timestamps):
        self.seen_rates.append(sample_rate)
        self.seen_lens.append(len(audio))
        return BackendResult(text="ok", words=[WordTiming("ok", 0.0, 0.1, 0.95)])


def test_transcribe_file_rejects_corrupt_file(tmp_path):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"not an audio file at all")
    engine = STTEngine(model="tiny", device="cpu", language="en",
                       backend=_UnreachableBackend(), vad=object())
    with pytest.raises(Exception):
        engine.transcribe_file(str(p))


def test_transcribe_file_resamples_and_downmixes_stereo(tmp_path):
    p = tmp_path / "stereo_44k.wav"
    sr = 44100
    n = int(0.2 * sr)
    left = (np.sin(np.linspace(0, 100, n)) * 10000).astype(np.int16)
    stereo = np.column_stack([left, left]).reshape(-1)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(stereo.tobytes())

    backend = _EchoRateBackend()
    engine = STTEngine(model="tiny", device="cpu", language="en",
                       backend=backend, vad=object())
    res = engine.transcribe_file(str(p))
    assert res.text == "ok"
    assert backend.seen_rates == [16000]
    assert abs(backend.seen_lens[0] - int(0.2 * 16000)) <= 600
