import os
import threading

import numpy as np
import pytest

from openvox.audio.hal.adapters import ArrayCapture, MemoryPlayback
from openvox.core.config import load_config
from openvox.core.errors import LifecycleError
from openvox.core.events import PlaybackStateChanged, RuntimeStateChanged, STTFinal
from openvox.core.lifecycle import LifecycleState
from openvox.core.runtime import Runtime
from openvox.stt import FinalResult
from openvox.stt.engine.backend import BackendResult, StreamingBackend
from openvox.tts.backend import TTSResult

SR = 16000


class EnergyVAD:
    def is_speech(self, frame):
        return float(np.max(np.abs(frame))) > 0.1

    def reset(self):
        pass


class LoudnessBackend(StreamingBackend):
    """'goodbye' for loud audio, 'hello' for quieter speech."""

    def transcribe(self, audio, sample_rate, language, word_timestamps):
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        return BackendResult(text="goodbye" if peak > 0.7 else "hello")


class FakeTTSBackend:
    def stream_segments(self, segments, voice_id, speed):
        for _ in segments:
            yield TTSResult(np.full(2400, 0.01, np.float32), 24000)   # 0.1 s each


class CountingCapture(ArrayCapture):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.opens = 0

    def open(self, fmt, frame_ms):
        self.opens += 1
        super().open(fmt, frame_ms)


def _speech(*parts):
    """parts: (seconds, amplitude) - amplitude 0 is silence."""
    chunks = [np.full(int(s * SR), a, np.float32) * np.sign(np.sin(np.arange(int(s * SR))))
              for s, a in parts]
    return np.concatenate(chunks).astype(np.float32)


def test_lifecycle_and_events():
    rt = Runtime(load_config(env={}))
    seen = []
    rt.events.subscribe(seen.append, RuntimeStateChanged)
    with rt:
        assert rt.state is LifecycleState.RUNNING
        rt.events.flush(2)
        transitions = [(e.old, e.new) for e in seen]
    assert rt.state is LifecycleState.STOPPED
    assert transitions == [("created", "starting"), ("starting", "running")]
    rt.stop()                                     # idempotent
    with pytest.raises(LifecycleError):
        rt.capture_bus()


def test_policy_switches_are_applied_and_restored(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENVOX_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    cfg = load_config(overrides={"runtime": {"policy": "sovereign"},
                                 "models": {"allow_download": False,
                                            "cache_dir": str(tmp_path)}}, env={})
    with Runtime(cfg) as rt:
        assert rt.offline
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["OPENVOX_CACHE_DIR"] == str(tmp_path)
    assert "OPENVOX_OFFLINE" not in os.environ and "HF_HUB_OFFLINE" not in os.environ


def test_stt_streams_share_one_capture_device_and_publish_finals():
    cap = CountingCapture(_speech((0.2, 0), (0.5, 0.5), (0.8, 0)), SR, realtime=True)
    with Runtime(load_config(env={}), capture_device=cap) as rt:
        finals = []
        rt.events.subscribe(finals.append, STTFinal)
        stt = rt.stt(backend=LoudnessBackend(), vad=EnergyVAD())
        other = rt.stt(backend=LoudnessBackend(), vad=EnergyVAD())
        results = {}

        def listen(name, engine):
            for ev in engine.stream():
                if isinstance(ev, FinalResult):
                    results[name] = ev.text
                    return

        threads = [threading.Thread(target=listen, args=(n, e))
                   for n, e in (("a", stt), ("b", other))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        rt.events.flush(2)
    assert results == {"a": "hello", "b": "hello"}
    assert cap.opens == 1
    assert [e.text for e in finals] == ["hello", "hello"]


def test_tts_plays_through_runtime_device_and_reports_states():
    devices = []

    def factory():
        devices.append(MemoryPlayback())
        return devices[-1]

    with Runtime(load_config(env={}), playback_factory=factory) as rt:
        states = []
        rt.events.subscribe(states.append, PlaybackStateChanged)
        tts = rt.tts(backend=FakeTTSBackend())
        h = tts.say_stream("One sentence. Two sentences.")
        h.wait(5)
        rt.events.flush(2)
    assert h.state.value == "completed"
    assert len(devices[0].audio) == 4800 and devices[0].fmt.sample_rate == 24000
    assert [s.new for s in states][-1] == "completed"
    assert "playing" in [s.new for s in states]


def test_tts_stop_reports_cancelled():
    gate = threading.Event()

    class Slow(FakeTTSBackend):
        def stream_segments(self, segments, voice_id, speed):
            for r in super().stream_segments(segments, voice_id, speed):
                yield r
                gate.wait(5)

    with Runtime(load_config(env={}), playback_factory=MemoryPlayback) as rt:
        h = rt.tts(backend=Slow()).say_stream("A. B. C.")
        h.stop()
        gate.set()
        h.wait(5)
        for _ in range(200):
            if h.done:
                break
            threading.Event().wait(0.01)
        assert h.state.value == "cancelled"


def test_agent_listens_and_watches_for_barge_in_on_one_microphone():
    # "hello" (quiet speech), pause, "goodbye" (loud) = the stop phrase
    audio = _speech((0.3, 0), (0.5, 0.5), (1.0, 0), (0.5, 0.9), (0.8, 0))
    cap = CountingCapture(audio, SR, realtime=True)
    asked = []
    cfg = load_config(overrides={"agent": {"stop_phrase": "goodbye", "barge_in": True},
                                 "audio": {"aec": "none"}}, env={})
    import openvox.stt.audio.sources as sources
    def _no_mic(*a, **k):
        raise AssertionError("the agent opened its own microphone")
    orig_mic = sources.MicSource
    sources.MicSource = _no_mic
    import openvox.audio.bus as bus_mod
    readers = []
    orig_reader = bus_mod.CaptureBus.reader
    def _reader(self, name=None, **kw):
        readers.append(name)
        return orig_reader(self, name, **kw)
    bus_mod.CaptureBus.reader = _reader
    try:
        _run_agent(cfg, cap, asked)
    finally:
        sources.MicSource = orig_mic
        bus_mod.CaptureBus.reader = orig_reader
    assert asked == ["hello"]
    assert cap.opens == 1, "listening and barge-in must share one capture device"
    assert "barge-in" in readers, "the barge-in watcher must read the shared capture bus"


def _run_agent(cfg, cap, asked):
    with Runtime(cfg, capture_device=cap, playback_factory=MemoryPlayback) as rt:
        agent = rt.agent(lambda text, history: asked.append(text) or "Hi there.",
                         stt=rt.stt(backend=LoudnessBackend(), vad=EnergyVAD()),
                         tts=rt.tts(backend=FakeTTSBackend()))
        t = threading.Thread(target=agent.run)
        t.start()
        t.join(10)
        assert not t.is_alive(), "agent did not reach the stop phrase"
