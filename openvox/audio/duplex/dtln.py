"""DTLN-aec neural echo cancellation (Westhausen & Meyer, Interspeech 2021).

Pretrained models: https://github.com/breizhn/DTLN-aec (MIT licence). Two
stateful networks per 8 ms hop: stage 1 masks the microphone's magnitude
spectrum given the loopback (far-end) spectrum; stage 2 refines the result
in a learned time-domain basis. 16 kHz only. Runs with Google's LiteRT
(``pip install ai-edge-litert``), the TensorFlow Lite runtime.

The models are not bundled: place ``dtln_aec_<size>_1.tflite`` and
``dtln_aec_<size>_2.tflite`` in ``<cache>/aec/dtln`` (or pass ``model_dir``).
"""
from __future__ import annotations

import os

import numpy as np

BLOCK = 512
SHIFT = 128
SIZES = (128, 256, 512)


def cache_model_dir() -> str:
    from openvox._paths import cache_dir
    return cache_dir("aec/dtln")


def model_dir_default() -> str:
    """The verified model store's DTLN-aec entry if installed, else the cache."""
    from openvox.models.local import DTLN_ID, installed_path
    return installed_path(DTLN_ID) or cache_model_dir()


def dtln_available(size: int = 128, model_dir: str | None = None) -> bool:
    try:
        import ai_edge_litert.interpreter  # noqa: F401
    except Exception:
        return False
    d = model_dir or model_dir_default()
    return all(os.path.isfile(os.path.join(d, f"dtln_aec_{size}_{k}.tflite")) for k in (1, 2))


class DTLNEchoCanceller:
    name = "dtln"

    def __init__(self, sample_rate: int = 16000, *, size: int = 128,
                 model_dir: str | None = None, threads: int = 1) -> None:
        if sample_rate != 16000:
            raise ValueError("DTLN-aec runs at 16 kHz")
        if size not in SIZES:
            raise ValueError(f"DTLN-aec size must be one of {SIZES}")
        try:
            from ai_edge_litert.interpreter import Interpreter
        except Exception as exc:
            raise ImportError("DTLN-aec needs the LiteRT runtime: pip install ai-edge-litert") from exc
        d = model_dir or model_dir_default()
        paths = [os.path.join(d, f"dtln_aec_{size}_{k}.tflite") for k in (1, 2)]
        for p in paths:
            if not os.path.isfile(p):
                from openvox.core.errors import ModelNotProvisioned
                raise ModelNotProvisioned(f"DTLN-aec model missing: {p}")
        self.sample_rate = sample_rate
        self.size = size
        self._nets = []
        for p in paths:
            it = Interpreter(model_path=p, num_threads=threads)
            it.allocate_tensors()
            self._nets.append(it)
        # map inputs by name, not position: (signal, states, loopback)
        self._in = [self._inputs(it) for it in self._nets]
        self._out = [[d["index"] for d in it.get_output_details()] for it in self._nets]
        self.reset()

    @staticmethod
    def _inputs(it):
        det = {d["name"]: d for d in it.get_input_details()}
        names = sorted(det, key=lambda n: int(n.rsplit("_", 1)[-1].split(":")[0]))
        # Keras export order: signal = first input, loopback = second, states = third
        signal, loopback, states = (det[n] for n in names)
        if len(states["shape"]) != 4:
            raise ValueError("unexpected DTLN-aec model layout")
        return signal["index"], states["index"], loopback["index"], states["shape"]

    def reset(self) -> None:
        from openvox.audio.duplex.aec import _Blocker
        self._blocker = _Blocker(SHIFT)
        self._mic = np.zeros(BLOCK, np.float32)
        self._lpb = np.zeros(BLOCK, np.float32)
        self._ola = np.zeros(BLOCK, np.float32)
        self._states = [np.zeros(s[3], np.float32) for s in self._in]
        self._blocks = 0

    def _hop(self, d: np.ndarray, x: np.ndarray) -> np.ndarray:
        self._mic[:-SHIFT] = self._mic[SHIFT:]
        self._mic[-SHIFT:] = d
        self._lpb[:-SHIFT] = self._lpb[SHIFT:]
        self._lpb[-SHIFT:] = x
        spec = np.fft.rfft(self._mic).astype(np.complex64)
        lpb_mag = np.abs(np.fft.rfft(self._lpb)).astype(np.float32).reshape(1, 1, -1)
        n1, n2 = self._nets
        sig, st, lb, _ = self._in[0]
        n1.set_tensor(sig, np.abs(spec).astype(np.float32).reshape(1, 1, -1))
        n1.set_tensor(lb, lpb_mag)
        n1.set_tensor(st, self._states[0])
        n1.invoke()
        mask = n1.get_tensor(self._out[0][0])
        self._states[0] = n1.get_tensor(self._out[0][1])
        est = np.fft.irfft(spec * mask.reshape(-1)).astype(np.float32).reshape(1, 1, -1)
        sig, st, lb, _ = self._in[1]
        n2.set_tensor(sig, est)
        n2.set_tensor(lb, self._lpb.reshape(1, 1, -1))
        n2.set_tensor(st, self._states[1])
        n2.invoke()
        block = n2.get_tensor(self._out[1][0]).reshape(-1)
        self._states[1] = n2.get_tensor(self._out[1][1])
        self._ola[:-SHIFT] = self._ola[SHIFT:]
        self._ola[-SHIFT:] = 0.0
        self._ola += block
        self._blocks += 1
        return self._ola[:SHIFT].copy()

    def process(self, mic, ref):
        mic = np.asarray(mic, np.float32)
        ref = np.asarray(ref, np.float32)
        if len(mic) != len(ref):
            raise ValueError("mic and ref blocks must have the same length")
        return self._blocker.run(mic, ref, self._hop)

    @property
    def latency(self) -> int:
        return SHIFT + (BLOCK - SHIFT)            # re-chunking + the 512-sample window

    def stats(self) -> dict:
        return {"backend": self.name, "size": self.size, "hops": self._blocks}


class LinearThenDTLN:
    """The numpy linear canceller (no suppressor) feeding DTLN-aec."""

    name = "hybrid-dtln"

    def __init__(self, sample_rate: int = 16000, **kw) -> None:
        from openvox.audio.duplex.aec import NumpyEchoCanceller
        self.sample_rate = sample_rate
        self.linear = NumpyEchoCanceller(sample_rate, suppression=False)
        self.dtln = DTLNEchoCanceller(sample_rate, **kw)
        self._lag = self.linear.latency
        self._ref_tail = np.zeros(self._lag, np.float32)

    def process(self, mic, ref):
        ref = np.asarray(ref, np.float32)
        y = self.linear.process(mic, ref)
        r = np.concatenate([self._ref_tail, ref])
        self._ref_tail = r[len(r) - self._lag:]
        return self.dtln.process(y, r[:len(ref)])

    @property
    def latency(self) -> int:
        return self._lag + self.dtln.latency

    def reset(self) -> None:
        self.linear.reset()
        self.dtln.reset()
        self._ref_tail = np.zeros(self._lag, np.float32)

    def stats(self) -> dict:
        return {"backend": self.name, "linear": self.linear.stats(), "dtln": self.dtln.stats()}
