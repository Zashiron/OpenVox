import threading
import time

import numpy as np
import pytest

from openvox.audio.bus import CaptureBus, ReaderSource
from openvox.audio.hal.adapters import ArrayCapture, NullCapture
from openvox.audio.types import AudioFormat
from openvox.core.errors import AudioDeviceError
from openvox.core.events import CaptureGap, EventBus


class Gated:
    """Capture device that releases one frame per ``step()`` call."""
    id = "gated"

    def __init__(self, n=512):
        self.n, self.opens, self.closed = n, 0, False
        self._sem = threading.Semaphore(0)
        self._fmt = None
        self.fail_after = None

    def open(self, fmt, frame_ms):
        self._fmt, self.opens = fmt, self.opens + 1

    def frames(self):
        from openvox.audio.types import AudioFrame
        seq = 0
        while not self.closed:
            if not self._sem.acquire(timeout=0.05):
                continue
            if self.fail_after is not None and seq >= self.fail_after:
                raise OSError("device unplugged")
            yield AudioFrame(np.full(self.n, seq, np.float32), self._fmt,
                             t_start=seq * self.n / self._fmt.sample_rate, seq=seq)
            seq += 1

    def step(self, k=1):
        for _ in range(k):
            self._sem.release()

    def close(self):
        self.closed = True

    def stats(self):
        return {}


def _wait(pred, timeout=2.0):
    t0 = time.monotonic()
    while not pred():
        if time.monotonic() - t0 > timeout:
            raise AssertionError("condition not reached")
        time.sleep(0.005)


def test_two_readers_see_the_same_frames_from_one_open():
    dev = Gated()
    with CaptureBus(dev, AudioFormat(16000)) as bus:
        a, b = bus.reader("a"), bus.reader("b")
        dev.step(3)
        got_a = [int(a.read(1).samples[0]) for _ in range(3)]
        got_b = [int(b.read(1).samples[0]) for _ in range(3)]
    assert got_a == got_b == [0, 1, 2]
    assert dev.opens == 1


def test_reader_from_now_skips_earlier_audio_but_history_includes_it():
    dev = Gated()
    with CaptureBus(dev, AudioFormat(16000)) as bus:
        dev.step(5)
        _wait(lambda: bus.stats()["frames"] == 5)
        late = bus.reader("late")
        back = bus.reader("back", history_s=0.064)          # two 32 ms frames
        dev.step(1)
        assert int(late.read(1).samples[0]) == 5
        assert [int(back.read(1).samples[0]) for _ in range(3)] == [3, 4, 5]


def test_lagging_reader_skips_ahead_and_reports_gap():
    events = EventBus()
    gaps = []
    events.subscribe(gaps.append, CaptureGap)
    dev = Gated()
    with CaptureBus(dev, AudioFormat(16000), buffer_s=1.0, reader_lag_s=0.32,
                    events=events) as bus:
        r = bus.reader("slow")
        dev.step(30)
        _wait(lambda: bus.stats()["frames"] == 30)
        first = int(r.read(1).samples[0])
    events.flush(2)
    assert first == 20                                     # only the last 10 frames kept
    assert r.skipped_frames == 20
    assert gaps and gaps[0].frames == 20


def test_closing_a_reader_ends_its_iteration_but_not_the_bus():
    dev = Gated()
    with CaptureBus(dev, AudioFormat(16000)) as bus:
        r = bus.reader()
        out = []
        t = threading.Thread(target=lambda: out.extend(r))
        t.start()
        dev.step(2)
        _wait(lambda: len(out) == 2)
        r.close()
        t.join(2)
        assert not t.is_alive()
        assert bus.running
        r2 = bus.reader()
        dev.step(1)
        assert r2.read(1) is not None


def test_device_failure_surfaces_to_readers():
    dev = Gated()
    dev.fail_after = 1
    bus = CaptureBus(dev, AudioFormat(16000)).start()
    r = bus.reader()
    dev.step(2)
    assert r.read(1) is not None
    with pytest.raises(AudioDeviceError, match="unplugged"):
        r.read(2)
    assert not bus.running
    bus.stop()


def test_resampling_reader_yields_fixed_frames_and_all_audio():
    audio = np.random.default_rng(0).standard_normal(48000).astype(np.float32) * 0.1
    bus = CaptureBus(ArrayCapture(audio, 48000), AudioFormat(48000), buffer_s=5,
                     reader_lag_s=5).start()
    r = bus.reader("stt", sample_rate=16000, history_s=5)
    frames = list(r)
    bus.stop()
    assert {len(f.samples) for f in frames} == {512}
    assert sum(len(f.samples) for f in frames) >= 16000
    assert all(f.fmt.sample_rate == 16000 for f in frames)


def test_reader_source_plugs_into_frame_source_api():
    bus = CaptureBus(NullCapture(0.2, realtime=False), AudioFormat(16000), buffer_s=5,
                     reader_lag_s=5).start()
    src = ReaderSource(bus.reader(history_s=5))
    n = sum(1 for _ in src.frames())
    src.close()
    bus.stop()
    assert src.sample_rate == 16000 and n == 6
