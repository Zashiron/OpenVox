"""A speech handle reports COMPLETED and frees its device on its own: a
caller that never waits (the daemon's speak) still sees the final state."""
import time

import numpy as np

from openvox.audio.hal.adapters import MemoryPlayback, NullCapture
from openvox.core.config import load_config
from openvox.core.runtime import Runtime
from openvox.tts import TTSEngine
from openvox.tts.backend import TTSResult
from openvox.tts.stream import PlaybackState


class _Tone:
    sample_rate = 24000

    def synthesize(self, text, voice, speed):
        return TTSResult(audio=np.full(2400, 0.1, np.float32), sample_rate=24000)

    def stream_segments(self, segments, voice, speed):
        for _ in segments:
            yield self.synthesize("", voice, speed)

    def voices(self):
        return ["af_heart"]


def test_handle_completes_and_closes_device_without_wait():
    cfg = load_config(env={}, overrides={"audio": {"aec": "none"}})
    playback = MemoryPlayback()
    seen = []
    with Runtime(cfg, capture_device=NullCapture(), playback_factory=lambda: playback) as rt:
        rt.events.subscribe(lambda e: seen.append(getattr(e, "new", None)))
        handle = TTSEngine(backend=_Tone(), runtime=rt).say_stream("One. Two.")
        deadline = time.monotonic() + 5
        while handle.state is not PlaybackState.COMPLETED and time.monotonic() < deadline:
            time.sleep(0.01)
        assert handle.state is PlaybackState.COMPLETED
        deadline = time.monotonic() + 2
        while "completed" not in seen and time.monotonic() < deadline:
            time.sleep(0.01)
        assert "completed" in seen                      # published, not just computed
        assert len(playback.audio) == 4800
        assert handle._player._stream is None           # device released
