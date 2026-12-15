"""Concurrent cloned-voice requests must never speak in each other's voice."""
import threading
import time

import numpy as np

from openvox.clone.chatterbox_backend import ChatterboxBackend


class _Wav:
    def __init__(self, v): self._v = v
    def squeeze(self, d): return self
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return np.full(4, self._v, dtype=np.float32)


class _Conds:
    def __init__(self, voice): self.voice = voice
    def to(self, device): return self


class _SlowModel:
    """Reads model.conds at the start and end of generation, like Chatterbox."""
    sr = 24000
    device = "cpu"
    def __init__(self): self.conds = None
    def generate(self, text, **kw):
        voice = self.conds.voice
        time.sleep(0.02)                     # another request could swap conds here
        assert self.conds.voice == voice, "conditioning changed mid-generation"
        return _Wav(voice)


def test_parallel_profile_requests_keep_their_own_voice():
    model = _SlowModel()
    backends = []
    for _ in range(2):
        b = ChatterboxBackend(device="cpu")
        b._model = model                     # same shared model...
        backends.append(b)
    lock = threading.RLock()
    for b in backends:
        b._lock = lock                       # ...and its shared lock
    results, errors = {}, []

    def run(i):
        try:
            out = backends[i % 2].clone_from_profile("hi", _Conds(float(i)), 0.5, 0.5)
            results[i] = float(out.audio[0])
        except AssertionError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors
    assert results == {i: float(i) for i in range(8)}
