from openvox.tts.kokoro_backend import _choose_provider

def test_cuda_selected_when_available():
    got = _choose_provider("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert got == "CUDAExecutionProvider"

def test_cuda_requested_but_unavailable_falls_to_cpu():
    # The real-world case: CPU-only onnxruntime advertises Azure + CPU only.
    got = _choose_provider("cuda", ["AzureExecutionProvider", "CPUExecutionProvider"])
    assert got == "CPUExecutionProvider"

def test_cpu_device_always_cpu():
    got = _choose_provider("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert got == "CPUExecutionProvider"


def test_auto_provider_uses_the_cached_measurement(monkeypatch):
    import types
    from openvox.tts import kokoro_backend as kb
    fake_ort = types.SimpleNamespace(__version__="9.9")
    monkeypatch.setattr("openvox.core.devices.device_signature", lambda d, gpu=None: d)
    monkeypatch.setattr("openvox.core.devices.load_tuning",
                        lambda: {"cuda+cpu|ort-9.9|kokoro-v1.0|provider": {"best": "CPUExecutionProvider"}})
    assert kb._auto_provider(fake_ort, "m", "v") == "CPUExecutionProvider"


def test_auto_provider_needs_a_clear_gpu_win(monkeypatch):
    import sys
    import types
    import numpy as np
    from openvox.tts import kokoro_backend as kb
    saved = {}
    speed = {"CPUExecutionProvider": 1.0, "CUDAExecutionProvider": 1.1}   # GPU only 10% faster

    class FakeKokoro:
        @classmethod
        def from_session(cls, sess, voices):
            k = cls()
            k.prov = sess
            return k

        def create(self, text, voice, speed, lang):
            import time
            time.sleep(0.01 / speed_of[self.prov])
            return np.zeros(240), 24000

    speed_of = speed
    fake_ort = types.SimpleNamespace(__version__="9.9",
                                     InferenceSession=lambda path, providers: providers[0])
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=FakeKokoro))
    monkeypatch.setattr("openvox.core.devices.device_signature", lambda d, gpu=None: d)
    monkeypatch.setattr("openvox.core.devices.load_tuning", lambda: {})
    monkeypatch.setattr("openvox.core.devices.save_tuning", lambda k, e: saved.update({k: e}))
    assert kb._auto_provider(fake_ort, "m", "v") == "CPUExecutionProvider"
    assert list(saved.values())[0]["best"] == "CPUExecutionProvider"
    speed["CUDAExecutionProvider"] = 3.0
    assert kb._auto_provider(fake_ort, "m", "v") == "CUDAExecutionProvider"
