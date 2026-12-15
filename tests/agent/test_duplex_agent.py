"""The voice agent in a simulated room: loudspeaker echo reaches the
microphone, a simulated user talks. Real Silero VAD drives listening and
barge-in; transcription and synthesis are stubbed. Runs in real time."""
import threading
import time

import numpy as np
import pytest

pytest.importorskip("pysilero_vad")

from openvox.audio.duplex.evaluate import speech
from openvox.audio.duplex.simulate import SimulatedRoom
from openvox.audio.resample import resample
from openvox.core.config import load_config
from openvox.core.runtime import Runtime
from openvox.stt.audio.vad import SileroVAD
from openvox.stt.engine.backend import BackendResult, StreamingBackend
from openvox.tts.backend import TTSResult

pytestmark = pytest.mark.integration
SR = 16000


class PeakBackend(StreamingBackend):
    """'goodbye' for loud speech (the stop phrase), 'hello' otherwise."""

    def transcribe(self, audio, sample_rate, language, word_timestamps):
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        return BackendResult(text="goodbye" if peak > 0.45 else "hello")


class SpeechTTS:
    """1.5 s of speech per segment, at Kokoro's 24 kHz."""

    def stream_segments(self, segments, voice_id, speed):
        for i, _ in enumerate(segments):
            yield TTSResult(resample(speech(1.5, 40 + i), SR, 24000), 24000)


def _near(*parts):
    """parts: (start_s, duration_s, rms_level)."""
    track = np.zeros(int(14 * SR), np.float32)
    for start, dur, level in parts:
        talk = speech(dur, int(start * 10), pitch=0.8, level=level)
        a = int(start * SR)
        track[a:a + len(talk)] = talk
    return track


def _run_agent(aec: str, near: np.ndarray, seconds: float):
    room = SimulatedRoom(sample_rate=SR, near=near, echo_gain=1.0, latency_ms=40, seed=3)
    cfg = load_config(env={}, overrides={
        "audio": {"aec": aec, "aec_warmup_s": 2.0},
        "agent": {"stop_phrase": "goodbye", "barge_in": True, "barge_in_debounce_s": 0.3}})
    states, asked = [], []
    t0 = time.monotonic()
    rt = Runtime(cfg, capture_device=room.microphone, playback_factory=room.speaker).start()
    agent = rt.agent(lambda text, history: asked.append(text) or "One. Two. Three. Four.",
                     stt=rt.stt(backend=PeakBackend(), vad=SileroVAD(sample_rate=SR)),
                     tts=rt.tts(backend=SpeechTTS()),
                     on_state=lambda s: states.append((round(time.monotonic() - t0, 2), s)))
    def run():
        try:
            agent.run()
        except Exception:          # the test stops the runtime under a still-running agent
            pass

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(seconds)
    finished = not th.is_alive()
    health = rt.health()
    rt.stop()
    return states, asked, finished, health


def test_with_echo_cancellation_the_agent_does_not_interrupt_itself():
    near = _near((0.3, 0.9, 0.05), (9.5, 0.9, 0.12))       # "hello" ... later "goodbye"
    states, asked, finished, health = _run_agent("numpy", near, 13.0)
    assert asked == ["hello"]
    assert "interrupted" not in [s for _, s in states], states
    assert finished, "the stop phrase after playback was not heard"
    assert health["duplex"]["state"] == "full_duplex"


def test_without_echo_cancellation_the_agent_hears_itself():
    near = _near((0.3, 0.9, 0.05))
    states, asked, finished, _ = _run_agent("none", near, 8.0)
    assert "interrupted" in [s for _, s in states], states


def test_with_echo_cancellation_a_real_user_can_still_barge_in():
    near = _near((0.3, 0.9, 0.05), (5.5, 1.2, 0.05))        # talks over the reply at 5.5 s
    states, asked, finished, _ = _run_agent("numpy", near, 9.0)
    when = [t for t, s in states if s == "interrupted"]
    assert when, states
    assert 5.5 < when[0] < 8.0
    assert asked[:2] == ["hello", "hello"]                   # the interruption became a turn
