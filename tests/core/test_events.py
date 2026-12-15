import threading
import time

from openvox.core.events import (BusOverflow, EventBus, PlaybackStateChanged, STTFinal,
                                 STTPartial)


def test_delivers_to_matching_subscribers_only():
    bus = EventBus()
    finals, everything = [], []
    s1 = bus.subscribe(finals.append, STTFinal)
    s2 = bus.subscribe(everything.append)
    bus.publish(STTPartial(text="he", committed="", volatile="he"))
    bus.publish(STTFinal(text="hello", start=0.0, end=1.0))
    assert bus.flush(5)
    assert [e.text for e in finals] == ["hello"]
    assert [e.type for e in everything] == ["STTPartial", "STTFinal"]
    s1.close(); s2.close()


def test_slow_subscriber_never_blocks_publish_and_reports_overflow():
    bus = EventBus()
    gate = threading.Event()
    got = []

    def slow(e):
        gate.wait(5)
        got.append(e)

    sub = bus.subscribe(slow, maxsize=2)
    t0 = time.perf_counter()
    for i in range(50):
        bus.publish(PlaybackStateChanged(old=str(i), new=str(i)))
    assert time.perf_counter() - t0 < 0.5          # publish did not wait
    assert sub.dropped > 0
    gate.set()
    bus.publish(PlaybackStateChanged(old="x", new="y"))
    assert bus.flush(5)
    assert any(isinstance(e, BusOverflow) and e.dropped > 0 for e in got)
    sub.close()


def test_a_raising_subscriber_keeps_receiving():
    bus = EventBus()
    seen = []

    def bad(e):
        seen.append(e)
        raise RuntimeError("boom")

    sub = bus.subscribe(bad)
    bus.publish(STTFinal(text="a", start=0, end=0))
    bus.publish(STTFinal(text="b", start=0, end=0))
    assert bus.flush(5)
    assert [e.text for e in seen] == ["a", "b"]
    sub.close()
