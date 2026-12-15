import numpy as np
import pytest
from openvox.enhance.resemble_backend import _resolve_device, ResembleEnhanceBackend
from openvox.enhance.config import EnhanceConfig

def test_resolve_cuda_available():
    assert _resolve_device("cuda", True) == "cuda"

def test_resolve_cuda_unavailable():
    assert _resolve_device("cuda", False) == "cpu"

def test_resolve_cpu():
    assert _resolve_device("cpu", True) == "cpu"

@pytest.mark.integration
def test_enhances_and_upsamples():
    # 1 second of 16 kHz noise-ish speech proxy from the STT fixture
    import wave
    with wave.open("tests/stt/fixtures/hello_world.wav") as w:
        sr = w.getframerate()
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    backend = ResembleEnhanceBackend(EnhanceConfig(device="cpu", nfe=32))
    result = backend.enhance(audio, sr)
    assert result.audio.dtype == np.float32
    assert result.sample_rate == 44100                  # bandwidth-extended
    assert len(result.audio) > len(audio)               # upsampled 16k -> 44.1k
    rms = float(np.sqrt(np.mean(result.audio ** 2)))
    assert rms > 0.005


def _hello():
    import wave
    with wave.open("tests/stt/fixtures/hello_world.wav") as w:
        sr = w.getframerate()
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0, sr


@pytest.mark.integration
def test_isolated_enhancement_leaves_the_host_process_untouched():
    """Spec 17 (Phase 4): resemble-enhance runs in a child process; its
    deepspeed stubs, PosixPath patch and the library itself never reach the
    host's sys.modules / pathlib."""
    import os
    import pathlib
    import sys
    heavy = ("resemble_enhance", "deepspeed")
    assert not [m for m in sys.modules if m.split(".")[0] in heavy], "polluted before the test"
    posix_before = pathlib.PosixPath
    audio, sr = _hello()
    backend = ResembleEnhanceBackend(EnhanceConfig(device="cpu", nfe=8, denoise_only=True))
    try:
        result = backend.enhance(audio, sr)
        assert len(result.audio) > 0
        assert backend._proc is not None and backend._proc.pid != os.getpid()
        assert not [m for m in sys.modules if m.split(".")[0] in heavy]
        assert pathlib.PosixPath is posix_before
    finally:
        backend.close()


@pytest.mark.integration
def test_a_dead_enhancement_worker_is_reported_and_replaced():
    audio, sr = _hello()
    backend = ResembleEnhanceBackend(EnhanceConfig(device="cpu", nfe=8, denoise_only=True))
    try:
        backend.enhance(audio, sr)
        first = backend._proc.pid
        backend._proc.kill()                                   # dies between calls:
        backend._proc.join(5)
        assert len(backend.enhance(audio, sr).audio) > 0      # replaced silently
        assert backend._proc.pid != first

        real = backend._ensure_worker

        def dies_mid_request():
            conn = real()
            backend._proc.kill()
            backend._proc.join(5)
            return conn
        backend._ensure_worker = dies_mid_request              # dies during a call:
        with pytest.raises(RuntimeError, match="worker exited"):
            backend.enhance(audio, sr)
        backend._ensure_worker = real
        assert len(backend.enhance(audio, sr).audio) > 0      # a fresh worker
    finally:
        backend.close()
