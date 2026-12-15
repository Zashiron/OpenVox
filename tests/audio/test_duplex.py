import threading
import time

import numpy as np
import pytest

from openvox.audio.bus import CaptureBus
from openvox.audio.duplex.aec import (NumpyEchoCanceller, WarmupGuard, create_echo_canceller,
                                      webrtc_available)
from openvox.audio.duplex.coordinator import DuplexCoordinator, ReferenceFIFO
from openvox.audio.hal.adapters import MemoryPlayback
from openvox.audio.types import AudioFormat, AudioFrame
from openvox.core.errors import AudioDeviceError
from openvox.core.events import CaptureLost, CaptureRecovered, DuplexState, EventBus

SR = 16000


def _echo_pair(seconds=6.0, delay=300, gain=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(int(seconds * SR)) * 0.05).astype(np.float32)
    d = (np.concatenate([np.zeros(delay), x])[:len(x)] * gain).astype(np.float32)
    return d, x


def _dbfs(x):
    return 10 * np.log10(np.mean(np.square(x)) + 1e-20)


def _run(aec, mic, ref, n=512):
    return np.concatenate([aec.process(mic[i:i + n], ref[i:i + n]) for i in range(0, len(mic), n)])


# ------------------------------------------------------------------ cancellers

@pytest.mark.parametrize("backend", ["numpy", "webrtc", "hybrid"])
def test_canceller_removes_a_simple_echo(backend):
    if backend in ("webrtc", "hybrid") and not webrtc_available():
        pytest.skip("livekit not installed")
    d, x = _echo_pair()
    aec = create_echo_canceller(backend, SR)
    out = _run(aec, d, x)
    tail = slice(4 * SR, None)
    erle = 10 * np.log10(np.mean(d[tail] ** 2) / np.mean(out[tail] ** 2))
    assert erle > 20, f"{backend} ERLE only {erle:.1f} dB"


def test_numpy_canceller_is_transparent_without_playback():
    rng = np.random.default_rng(1)
    near = (rng.standard_normal(3 * SR) * 0.05).astype(np.float32)
    aec = NumpyEchoCanceller(SR)
    out = _run(aec, near, np.zeros_like(near))
    lat = aec.latency
    np.testing.assert_allclose(out[lat + 1024:], near[1024:len(near) - lat], atol=1e-4)


def test_numpy_canceller_finds_a_long_bulk_delay():
    d, x = _echo_pair(seconds=8.0, delay=int(0.26 * SR))          # beyond the 192 ms tail
    aec = NumpyEchoCanceller(SR, suppression=False)
    out = _run(aec, d, x)
    assert aec.stats()["bulk_delay_ms"] > 50
    tail = slice(6 * SR, None)
    assert 10 * np.log10(np.mean(d[tail] ** 2) / np.mean(out[tail] ** 2)) > 15


def test_double_talk_keeps_the_converged_filter():
    d, x = _echo_pair(seconds=8.0)
    rng = np.random.default_rng(3)
    near = np.zeros_like(d)
    near[5 * SR:6 * SR] = rng.standard_normal(SR) * 0.08          # user talks over playback
    aec = NumpyEchoCanceller(SR, suppression=False)
    out = _run(aec, d + near, x)
    lat = aec.latency
    after = slice(6 * SR + lat + 2048, 8 * SR)                      # echo only again
    erle = 10 * np.log10(np.mean(d[after.start - lat:after.stop - lat] ** 2) /
                         np.mean(out[after] ** 2))
    assert erle > 20, f"filter damaged by double talk: {erle:.1f} dB"


def test_warmup_guard_mutes_only_while_learning_and_playing():
    d, x = _echo_pair(seconds=4.0)
    g = WarmupGuard(NumpyEchoCanceller(SR), warmup_s=1.0, hangover_s=0.1)
    out = _run(g, d, x)
    assert _dbfs(out[:SR // 2]) < -60 and np.any(out[:SR // 2])     # learning: muted to a noise floor
    assert not g.warming_up and np.any(out[2 * SR:] != 0)
    g2 = WarmupGuard(NumpyEchoCanceller(SR), warmup_s=1.0)
    quiet = np.full(SR, 0.01, np.float32)
    assert np.any(_run(g2, quiet, np.zeros_like(quiet)) != 0)       # no playback: not muted


# ------------------------------------------------------------------ coordinator

def test_reference_fifo_paces_and_clears():
    f = ReferenceFIFO(max_s=1.0, sample_rate=SR)
    f.push(np.ones(300, np.float32))
    a = f.pull(512)
    assert a[:300].sum() == 300 and a[300:].sum() == 0               # silence when empty
    f.push(np.ones(1000, np.float32))
    f.clear()
    assert f.pull(10).sum() == 0
    f.push(np.ones(SR * 2, np.float32))                              # bounded
    assert f.buffered <= SR and f.overflowed >= SR


def test_tap_feeds_reference_at_capture_rate_and_abort_clears_it():
    c = DuplexCoordinator(SR, backend="none")
    mem = MemoryPlayback()
    tap = c.wrap_playback(mem)
    tap.open(AudioFormat(24000))
    tap.write(np.ones(2400, np.float32))                             # 0.1 s at 24 kHz
    assert abs(c.reference.buffered - 1600) <= 64                    # 0.1 s at 16 kHz
    assert len(mem.audio) == 2400
    tap.abort()
    assert c.reference.buffered == 0 and mem.aborted


def test_coordinator_cancels_echo_in_frames():
    events = EventBus()
    states = []
    events.subscribe(states.append, DuplexState)
    c = DuplexCoordinator(SR, backend="numpy", warmup_s=0.5, events=events)
    d, x = _echo_pair(seconds=4.0)
    fmt = AudioFormat(SR)
    outs = []
    for i in range(0, len(d), 512):
        c.reference.push(x[i:i + 512])
        outs.append(c.process(AudioFrame(d[i:i + 512], fmt, t_start=i / SR, seq=i // 512)).samples)
    out = np.concatenate(outs)
    assert 10 * np.log10(np.mean(d[3 * SR:] ** 2) / np.mean(out[3 * SR:] ** 2)) > 20
    events.flush(2)
    assert [s.state for s in states][:2] == ["warming_up", "full_duplex"]


def test_coordinator_falls_back_to_half_duplex_when_too_slow():
    class Slow:
        name, sample_rate, latency = "slow", SR, 0

        def process(self, mic, ref):
            time.sleep(len(mic) / SR)                                # 100 % of real time
            return mic

        def reset(self):
            pass

        def stats(self):
            return {}

    c = DuplexCoordinator(SR, aec=Slow(), warmup_s=0)
    fmt = AudioFormat(SR)
    frame = AudioFrame(np.full(160, 0.1, np.float32), fmt, t_start=0, seq=0)
    for _ in range(60):
        c.process(frame)
    assert c.state == "half_duplex" and "real time" in c.stats()["reason"]
    c.reference.push(np.ones(160, np.float32))
    assert _dbfs(c.process(frame).samples) < -60                     # muted while playing
    for _ in range(int(0.3 * SR / 160) + 1):                         # echo-tail hangover
        c.process(frame)
    np.testing.assert_allclose(c.process(frame).samples, 0.1)        # no playback: mic passes


# ------------------------------------------------------------------ hot plug

class FlakyMic:
    """Fails after ``fail_after`` frames on its first open; works after reopening."""
    id = "flaky"

    def __init__(self, fail_after=5, unavailable_reopens=2):
        self.fail_after = fail_after
        self.unavailable = unavailable_reopens
        self.opens = 0
        self.closed = threading.Event()
        self.fmt = None

    def open(self, fmt, frame_ms):
        if self.opens and self.unavailable > 0:
            self.unavailable -= 1
            raise AudioDeviceError("device not present")
        self.opens += 1
        self.fmt = fmt
        self.closed.clear()

    def frames(self):
        seq = 0
        first = self.opens == 1
        while not self.closed.is_set():
            time.sleep(0.002)
            if first and seq >= self.fail_after:
                raise OSError("Device unavailable (unplugged)")
            yield AudioFrame(np.full(512, float(self.opens), np.float32), self.fmt,
                             t_start=0.0, seq=seq)
            seq += 1

    def close(self):
        self.closed.set()

    def stats(self):
        return {}


def test_capture_bus_reconnects_after_the_device_is_unplugged():
    events = EventBus()
    seen = []
    events.subscribe(seen.append, CaptureLost, CaptureRecovered)
    mic = FlakyMic()
    bus = CaptureBus(mic, AudioFormat(SR), events=events, reconnect=True,
                     reconnect_backoff=(0.01,)).start()
    r = bus.reader(history_s=10)
    values = []
    for _ in range(20):
        f = r.read(timeout=3)
        assert f is not None, "reader starved: device was not recovered"
        values.append(int(f.samples[0]))
    bus.stop()
    events.flush(2)
    assert values[:5] == [1] * 5 and values[-1] == 2                 # old device, then new
    assert bus.reconnects == 1 and bus.error is None
    kinds = [type(e).__name__ for e in seen]
    assert kinds == ["CaptureLost", "CaptureRecovered"]
    assert seen[1].attempts == 3                                     # two failed reopens first


def test_processor_failure_does_not_stop_capture():
    from openvox.audio.hal.adapters import ArrayCapture
    calls = []

    def bad(frame):
        calls.append(1)
        raise RuntimeError("boom")

    bus = CaptureBus(ArrayCapture(np.ones(SR, np.float32), SR), AudioFormat(SR),
                     buffer_s=5, reader_lag_s=5, processor=bad).start()
    frames = list(bus.reader(history_s=5))
    bus.stop()
    assert len(frames) == 32 and bus.processor_errors == len(calls) == 32


# ------------------------------------------------------------------ evaluation

def test_evaluation_harness_scores_backends():
    from openvox.audio.duplex.evaluate import SCENARIOS, evaluate
    pick = [s for s in SCENARIOS if s.name in ("echo_only", "double_talk")]
    r = evaluate(backends=("none", "numpy"), scenarios=pick)
    none, numpy_ = r["backends"]["none"]["scenarios"], r["backends"]["numpy"]["scenarios"]
    assert none["echo_only"]["false_barge_ins"] > 0                  # the problem exists
    assert numpy_["echo_only"]["false_barge_ins"] == 0               # and is solved
    assert numpy_["echo_only"]["erle_db"] > 20
    assert numpy_["double_talk"]["barge_in_detected"]


def test_duplex_check_scores_a_recording(monkeypatch):
    """`openvox duplex check` with a fake sounddevice whose 'room' is a delay."""
    import sys
    import types
    from openvox.audio.duplex import evaluate as ev

    fake = types.ModuleType("sounddevice")
    rng = np.random.default_rng(0)

    def playrec(data, samplerate, channels, dtype, device):
        echo = np.concatenate([np.zeros(400), data])[:len(data)] * 0.7
        return (echo + rng.standard_normal(len(data)) * 1e-4).astype(np.float32)[:, None]

    fake.playrec = playrec
    fake.wait = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    rec = ev.record_room(6.0)
    report = ev.evaluate_recording(rec, backends=("none", "numpy"))
    assert report["backends"]["numpy"]["erle_db"] > 20
    assert report["backends"]["none"]["erle_db"] == 0.0
    assert report["backends"]["numpy"]["false_after_warmup"] == 0


def test_webrtc_latency_is_measured_not_assumed():
    """The wrapper's declared latency must match the real output lag (AEC3 adds
    its own ~8 ms; a wrong value misaligns everything scored against it)."""
    if not webrtc_available():
        pytest.skip("livekit not installed")
    from openvox.audio.duplex.aec import WebRTCEchoCanceller
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(2 * SR) * 0.05).astype(np.float32)
    aec = WebRTCEchoCanceller(SR)
    y = _run(aec, x, np.zeros_like(x), n=160)
    size = 4 * len(x)
    c = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)), size)
    lag = int(np.argmax(c[:SR // 20]))
    assert abs(lag - aec.latency) <= 2, (lag, aec.latency)


def test_dtln_backend_is_eval_only_and_transparent_without_playback():
    from openvox.audio.duplex.dtln import dtln_available
    if not dtln_available():
        pytest.skip("ai-edge-litert or DTLN-aec models not installed")
    from openvox.core.config import load_config
    with pytest.raises(ValueError, match="aec must be"):
        load_config(env={}, overrides={"audio": {"aec": "dtln"}})
    from openvox.audio.duplex.evaluate import speech
    x = speech(3.0, 5).astype(np.float32)
    aec = create_echo_canceller("dtln", SR)
    y = _run(aec, x, np.zeros_like(x))
    lat = aec.latency
    level = 10 * np.log10(np.mean(y[lat:] ** 2) / np.mean(x[:len(x) - lat] ** 2))
    assert abs(level) < 1.0                                         # speech passes untouched
