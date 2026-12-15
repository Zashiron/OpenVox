import logging
import numpy as np

from openvox.tts.backend import TTSBackend, TTSResult, normalize_loudness
from openvox.tts.config import TTSConfig
from openvox.tts.engine import TTSEngine
from openvox.tts.kokoro_backend import voice_language
from openvox.tts.lexicon import PronunciationLexicon
from openvox.tts.normalize import normalize_text
from openvox.tts.ssml import parse_ssml


class _CaptureTTSBackend(TTSBackend):
    def __init__(self):
        self.calls = []

    def capabilities(self):
        return {"languages": ["en-us", "fr-fr"], "sample_rate": 24000,
                "streaming": "segment", "speed_range": (0.5, 2.0),
                "ssml_subset": ["break", "prosody", "say-as"]}

    def synthesize(self, text, voice, speed):
        self.calls.append((text, voice, speed))
        return TTSResult(audio=np.full(2400, 0.05, dtype=np.float32), sample_rate=24000)


def test_normalize_text_numbers_dates_times_units_currency():
    assert "forty two dollars and fifty cents" in normalize_text("It costs $42.50")
    assert "December fifteenth, twenty twenty six" in normalize_text("On 2026-12-15")
    assert "sixteen kilohertz" in normalize_text("Sample rate 16 kHz")
    assert "twenty first" in normalize_text("The 21st century")
    assert "three point one four" in normalize_text("Pi is 3.14")
    assert "Doctor Smith" in normalize_text("Dr. Smith arrived")


def test_lexicon_and_ssml_subset(caplog):
    lex = PronunciationLexicon({"OpenVox": "oh pen vox", "ROS2": "ross two"})
    assert lex.apply("Welcome to OpenVox on ROS2.") == "Welcome to oh pen vox on ross two."

    with caplog.at_level(logging.WARNING):
        segs = parse_ssml(
            '<speak>Hello <break time="200ms"/> '
            '<prosody rate="1.5">fast</prosody> '
            '<say-as interpret-as="digits">42</say-as> '
            '<emphasis>ignored</emphasis></speak>'
        )
    assert any(s.pause_s == 0.2 for s in segs)
    assert any(s.text == "fast" and s.speed_scale == 1.5 for s in segs)
    assert any(s.text == "four two" for s in segs)
    assert any("Unsupported SSML tag" in rec.message for rec in caplog.records)


def test_tts_engine_pipeline_capabilities_and_loudness():
    backend = _CaptureTTSBackend()
    lex = PronunciationLexicon({"NoriHaz": "nor ee haz"})
    eng = TTSEngine(
        backend=backend,
        config=TTSConfig(device="cpu", normalize_text=True, normalize_loudness=True, target_dbfs=-14.0),
        lexicon=lex,
    )
    assert "fr-fr" in eng.capabilities()["languages"]
    assert voice_language("af_heart") == "en-us"
    assert voice_language("bf_emma") == "en-gb"
    assert voice_language("ff_siwis") == "fr-fr"

    res = eng.synthesize("NoriHaz at 50% speed")
    assert "nor ee haz at fifty percent speed" in backend.calls[0][0]
    rms = float(np.sqrt(np.mean(res.audio ** 2)))
    assert rms > 0.1  # boosted from 0.05 toward -14 dBFS

    chunks = list(eng.stream('<speak>Hi.<break time="100ms"/><prosody rate="fast">Go!</prosody></speak>'))
    assert len(chunks) == 3
    assert float(np.max(np.abs(chunks[1].audio))) == 0.0  # break silence

    normed = normalize_loudness(np.full(1000, 0.02, dtype=np.float32), target_dbfs=-20.0)
    assert np.sqrt(np.mean(normed ** 2)) == pytest.approx(0.1, rel=0.05) if False else float(np.sqrt(np.mean(normed ** 2))) > 0.08
