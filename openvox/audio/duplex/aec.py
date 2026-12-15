"""Acoustic echo cancellation (spec section 7.6).

An :class:`EchoCanceller` removes the device's own playback (the *far end*, or
*reference*) from the microphone signal. Both are mono float32 at the
canceller's sample rate and arrive as equal-length blocks: ``process(mic,
ref)`` returns the cleaned microphone block, the same length. The reference
block must be the audio that was sent to the speaker no later than the echo of
it can reach the microphone (the duplex coordinator guarantees that).

Implementations:

* :class:`NumpyEchoCanceller` - built in, no dependencies: a partitioned-block
  frequency-domain adaptive filter (overlap-save NLMS) with a two-path
  (foreground/background) scheme that protects the converged filter during
  double talk, a GCC-PHAT bulk-delay estimator, and a residual-echo
  suppressor.
* :class:`WebRTCEchoCanceller` - WebRTC's AEC3 (plus optional noise
  suppression, high-pass and AGC) through the ``livekit`` wheel's audio
  processing module. Generally stronger; an optional dependency.
* :class:`NullEchoCanceller` - passthrough.
"""
from __future__ import annotations

import logging
import math
from typing import Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

BACKENDS = ("none", "numpy", "webrtc", "hybrid", "auto")
# Evaluated but not selectable in config: DTLN-aec had 930 (alone) and 122
# (after the linear filter) false barge-ins in the 30-minute soak, against 0
# for WebRTC AEC3 (spec appendix F). Kept so `openvox duplex check` can retest
# it on real rooms. Needs ai-edge-litert and the models in <cache>/aec/dtln.
EVAL_ONLY_BACKENDS = ("dtln", "hybrid-dtln")


@runtime_checkable
class EchoCanceller(Protocol):
    name: str
    sample_rate: int

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray: ...
    def reset(self) -> None: ...
    def stats(self) -> dict: ...


COMFORT_NOISE_DBFS = -70.0
_comfort_rng = np.random.default_rng(0x0FF1CE)


def comfort_noise(n: int, like: np.ndarray | None = None) -> np.ndarray:
    """What a muted microphone sends instead of exact zeros.

    Silero VAD is recurrent: after a stretch of exact digital silence (which
    no real microphone produces) its state makes it call faint residual echo
    speech for minutes afterwards; on the simulated rooms, muting with zeros
    turned 0 false barge-ins into 21. A -70 dBFS noise floor keeps it in its
    normal regime and is far below anything it would call speech."""
    out = (_comfort_rng.standard_normal(n) * 10 ** (COMFORT_NOISE_DBFS / 20)).astype(np.float32)
    return out if like is None else out.astype(like.dtype, copy=False)


class _Blocker:
    """Turns arbitrary-length (mic, ref) pairs into fixed blocks and back.

    Output lags input by at most one block; the first output samples are
    zeros until a full block has been processed."""

    def __init__(self, block: int) -> None:
        self.block = block
        self._mic = np.zeros(0, np.float32)
        self._ref = np.zeros(0, np.float32)
        self._out = np.zeros(block, np.float32)     # primes the one-block lag

    def run(self, mic: np.ndarray, ref: np.ndarray, fn) -> np.ndarray:
        n = len(mic)
        self._mic = np.concatenate([self._mic, mic])
        self._ref = np.concatenate([self._ref, ref])
        outs = [self._out]
        while len(self._mic) >= self.block:
            b = self.block
            outs.append(fn(self._mic[:b], self._ref[:b]).astype(np.float32))
            self._mic, self._ref = self._mic[b:], self._ref[b:]
        buf = np.concatenate(outs)
        out, self._out = buf[:n], buf[n:]
        return out

    @property
    def latency(self) -> int:
        return self.block


class NullEchoCanceller:
    name = "none"

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def process(self, mic, ref):
        return np.asarray(mic, np.float32)

    def reset(self) -> None:
        pass

    def stats(self) -> dict:
        return {"backend": self.name}


# =============================================================== built in

class NumpyEchoCanceller:
    """Partitioned-block frequency-domain adaptive filter with double-talk
    protection, bulk-delay estimation and residual-echo suppression."""

    name = "numpy"

    def __init__(self, sample_rate: int = 16000, *, block_ms: float = 16.0,
                 tail_ms: float = 192.0, max_delay_ms: float = 400.0,
                 step: float = 0.2, suppression: bool = True,
                 min_gain_db: float = -40.0, overestimate: float = 3.0) -> None:
        self.sample_rate = sr = int(sample_rate)
        self.B = B = max(32, 1 << int(round(math.log2(sr * block_ms / 1000))))
        self.P = max(1, int(math.ceil(tail_ms * sr / 1000 / B)))
        self.bins = B + 1
        self.step = step
        self.suppression = suppression
        self.min_gain = 10 ** (min_gain_db / 20)
        self.overestimate = overestimate
        self.max_delay = int(max_delay_ms * sr / 1000)
        self._blocker = _Blocker(B)
        self._win = np.sqrt(np.hanning(2 * B + 1)[:-1]).astype(np.float64)   # periodic sqrt-Hann
        self._gcc_len = 1 << int(math.ceil(math.log2(sr * 1.5)))
        self.reset()

    # ------------------------------------------------------------- state

    def reset(self) -> None:
        P, bins, B = self.P, self.bins, self.B
        self._X = np.zeros((P, bins), np.complex128)        # newest partition first
        self._Wf = np.zeros((P, bins), np.complex128)       # foreground (output) filter
        self._Wb = np.zeros((P, bins), np.complex128)       # background (adapting) filter
        self._x_prev = np.zeros(B)
        self._pow = np.full(bins, 1e-6)                     # smoothed reference power per bin
        self._Sd = self._Sf = self._Sb = 1e-9               # smoothed block energies
        self._delay = 0
        self._ref_hist = np.zeros(self.max_delay + B)       # delay line, newest at the end
        self._gcc_ref = np.zeros(self._gcc_len)
        self._gcc_mic = np.zeros(self._gcc_len)
        self._gcc_count = 0
        self._delay_votes: list[int] = []
        # residual echo suppressor
        self._e_prev = np.zeros(B)
        self._y_prev = np.zeros(B)
        self._ola = np.zeros(B)
        self._Pey = np.zeros(bins)
        self._Pyy = np.full(bins, 1e-9)
        self._gain = np.ones(bins)
        self._copies = self._resets = self._blocks = 0
        self._erle_num = self._erle_den = 1e-12

    def stats(self) -> dict:
        erle = 10 * math.log10(self._erle_num / self._erle_den) if self._erle_den > 1e-11 else 0.0
        return {"backend": self.name, "block": self.B, "partitions": self.P,
                "tail_ms": round(1000 * self.P * self.B / self.sample_rate),
                "bulk_delay_ms": round(1000 * self._delay / self.sample_rate, 1),
                "erle_db": round(erle, 1), "foreground_updates": self._copies,
                "background_resets": self._resets, "blocks": self._blocks}

    @property
    def latency(self) -> int:
        """Samples the output lags the input (blocking + suppressor overlap)."""
        return self.B * (2 if self.suppression else 1)

    # ------------------------------------------------------------- processing

    def process(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        mic = np.asarray(mic, np.float32)
        ref = np.asarray(ref, np.float32)
        if len(mic) != len(ref):
            raise ValueError("mic and ref blocks must have the same length")
        return self._blocker.run(mic, ref, self._block)

    def _delayed_ref(self, x: np.ndarray) -> np.ndarray:
        B = self.B
        h = self._ref_hist
        h[:-B] = h[B:]
        h[-B:] = x
        end = len(h) - self._delay
        return h[end - B:end].copy()        # a copy: the line shifts in place

    def _track_delay(self, d: np.ndarray, x: np.ndarray) -> None:
        """GCC-PHAT between raw reference and mic every ~0.25 s of active
        reference; move the bulk delay when two estimates agree."""
        B, n = self.B, self._gcc_len
        self._gcc_ref[:-B] = self._gcc_ref[B:]
        self._gcc_ref[-B:] = x
        self._gcc_mic[:-B] = self._gcc_mic[B:]
        self._gcc_mic[-B:] = d
        self._gcc_count += 1
        if self._gcc_count * B < self.sample_rate // 4:
            return
        self._gcc_count = 0
        if np.mean(self._gcc_ref ** 2) < 1e-6:
            return
        R = np.fft.rfft(self._gcc_ref, 2 * n)
        M = np.fft.rfft(self._gcc_mic, 2 * n)
        cross = M * np.conj(R)
        cc = np.fft.irfft(cross / (np.abs(cross) + 1e-12))
        lags = cc[:self.max_delay + 1]                      # mic lags reference
        peak = int(np.argmax(lags))
        conf = lags[peak] / (np.std(cc[:n]) + 1e-12)
        if conf < 8.0:
            return
        target = max(0, peak - self.B)                      # keep a block of pre-echo taps
        self._delay_votes = (self._delay_votes + [target])[-2:]
        covered = self._delay <= peak <= self._delay + (self.P - 1) * B
        if len(self._delay_votes) == 2 and abs(self._delay_votes[0] - target) <= B // 2 \
                and not covered:
            log.debug("echo bulk delay %d -> %d samples", self._delay, target)
            self._delay = target
            self._Wf[:] = 0
            self._Wb[:] = 0

    def _block(self, d: np.ndarray, x_raw: np.ndarray) -> np.ndarray:
        B = self.B
        d = d.astype(np.float64)
        x_raw = x_raw.astype(np.float64)
        self._blocks += 1
        self._track_delay(d, x_raw)
        x = self._delayed_ref(x_raw)

        X = np.fft.rfft(np.concatenate([self._x_prev, x]))
        self._x_prev = x
        self._X[1:] = self._X[:-1]
        self._X[0] = X

        yf = np.fft.irfft(np.sum(self._Wf * self._X, axis=0))[B:]
        yb = np.fft.irfft(np.sum(self._Wb * self._X, axis=0))[B:]
        ef, eb = d - yf, d - yb

        ex = float(np.dot(x, x))
        a = 0.75
        self._Sd = a * self._Sd + (1 - a) * float(np.dot(d, d))
        self._Sf = a * self._Sf + (1 - a) * float(np.dot(ef, ef))
        self._Sb = a * self._Sb + (1 - a) * float(np.dot(eb, eb))

        if ex > 1e-6 * B:                                   # far end active: adapt
            px = np.abs(X) ** 2
            # never let the normalizer lag a sudden rise in reference power,
            # or the first steps after silence are far too large
            self._pow = np.maximum(0.9 * self._pow + 0.1 * px, px)
            Eb = np.fft.rfft(np.concatenate([np.zeros(B), eb]))
            norm = self._pow + 1e-2 * np.mean(self._pow) + 1e-10
            G = np.conj(self._X) * Eb / norm
            g = np.fft.irfft(G, axis=1)[:, :B]              # gradient constraint
            G = np.fft.rfft(np.concatenate([g, np.zeros_like(g)], axis=1), axis=1)
            self._Wb += self.step * G
            # two-path control: promote a background filter that clearly
            # removes more echo; restore it when it diverged (double talk)
            if self._Sb < 0.7 * self._Sf and self._Sb < self._Sd:
                self._Wf[:] = self._Wb
                self._copies += 1
            elif self._Sb > 4.0 * min(self._Sf, self._Sd):
                self._Wb[:] = self._Wf
                self._resets += 1
            self._erle_num = 0.99 * self._erle_num + 0.01 * float(np.dot(d, d))
            self._erle_den = 0.99 * self._erle_den + 0.01 * float(np.dot(ef, ef))

        if not self.suppression:
            return ef
        return self._suppress(ef, yf, active=ex > 1e-6 * B)

    def _suppress(self, e: np.ndarray, y: np.ndarray, active: bool) -> np.ndarray:
        """Spectral residual-echo suppression on a 50%-overlap STFT."""
        B, w = self.B, self._win
        E = np.fft.rfft(w * np.concatenate([self._e_prev, e]))
        Y = np.fft.rfft(w * np.concatenate([self._y_prev, y]))
        self._e_prev, self._y_prev = e, y
        Pee = np.abs(E) ** 2
        Pyy = np.abs(Y) ** 2
        if active:
            lam = 0.9
            self._Pey = lam * self._Pey + (1 - lam) * np.abs(np.real(E * np.conj(Y)))
            self._Pyy = lam * self._Pyy + (1 - lam) * Pyy
            leak = np.clip(self._Pey / (self._Pyy + 1e-12), 0.0, 1.0)
            # residual = correlated leakage plus a floor for what the linear
            # filter cannot model (loudspeaker nonlinearity, misalignment)
            residual = (leak + 0.15) * Pyy * self.overestimate
            gain = np.clip(1.0 - residual / (Pee + 1e-12), self.min_gain, 1.0)
        else:
            gain = np.ones_like(Pee)
        # fast attack (suppress quickly), slower release
        rel = gain > self._gain
        self._gain = np.where(rel, 0.6 * self._gain + 0.4 * gain, gain)
        out = np.fft.irfft(self._gain * E) * w
        res = out[:B] + self._ola
        self._ola = out[B:]
        return res


# =============================================================== WebRTC

def webrtc_available() -> bool:
    try:
        from livekit import rtc  # noqa: F401
        return hasattr(rtc, "AudioProcessingModule")
    except Exception:
        return False


_WEBRTC_LATENCY: dict = {}          # (rate, options) -> AEC3 internal delay in samples


class WebRTCEchoCanceller:
    """WebRTC audio processing (AEC3) via the ``livekit`` package."""

    name = "webrtc"

    def __init__(self, sample_rate: int = 16000, *, noise_suppression: bool = False,
                 auto_gain_control: bool = False, high_pass_filter: bool = True,
                 delay_ms: int = 0) -> None:
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("WebRTC audio processing needs 8, 16, 32 or 48 kHz")
        try:
            from livekit import rtc
        except Exception as exc:
            raise ImportError('WebRTC echo cancellation needs the livekit package: '
                              'pip install "openvox[aec]"') from exc
        self._rtc = rtc
        self.sample_rate = sample_rate
        self._chunk = sample_rate // 100                        # 10 ms frames
        self._opts = dict(echo_cancellation=True, noise_suppression=noise_suppression,
                          high_pass_filter=high_pass_filter,
                          auto_gain_control=auto_gain_control)
        self._delay_ms = int(delay_ms)
        self.reset()

    def reset(self) -> None:
        self._apm = self._rtc.AudioProcessingModule(**self._opts)
        self._blocker = _Blocker(self._chunk)
        self._blocks = 0

    def set_delay_ms(self, delay_ms: float) -> None:
        self._delay_ms = max(0, int(round(delay_ms)))

    def _frame(self, a: np.ndarray):
        pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)
        return self._rtc.AudioFrame(pcm.tobytes(), self.sample_rate, 1, len(pcm))

    def _block(self, d: np.ndarray, x: np.ndarray) -> np.ndarray:
        rf = self._frame(x)
        self._apm.process_reverse_stream(rf)
        mf = self._frame(d)
        self._apm.set_stream_delay_ms(self._delay_ms)
        self._apm.process_stream(mf)
        self._blocks += 1
        return np.frombuffer(bytes(mf._data), np.int16).astype(np.float32) / 32767.0

    def process(self, mic, ref):
        mic = np.asarray(mic, np.float32)
        ref = np.asarray(ref, np.float32)
        if len(mic) != len(ref):
            raise ValueError("mic and ref blocks must have the same length")
        return self._blocker.run(mic, ref, self._block)

    @property
    def latency(self) -> int:
        """Our 10 ms re-chunking plus AEC3's own fixed processing delay
        (8-9 ms; about 14-15 ms with noise suppression or AGC), measured."""
        key = (self.sample_rate, tuple(sorted(self._opts.items())))
        if key not in _WEBRTC_LATENCY:
            _WEBRTC_LATENCY[key] = self._measure_internal_delay()
        return self._chunk + _WEBRTC_LATENCY[key]

    def _measure_internal_delay(self) -> int:
        """Run 1 s of noise through a scratch processor with the same options
        and a silent far end (AEC3's delay depends on a far end being
        present; the canceller always has one), and find the output lag by
        cross-correlation."""
        sr, n = self.sample_rate, self.sample_rate
        x = (np.random.default_rng(0).standard_normal(n) * 0.05).astype(np.float32)
        apm = self._rtc.AudioProcessingModule(**self._opts)
        silence = np.zeros(self._chunk, np.float32)
        out = []
        for i in range(0, n - self._chunk + 1, self._chunk):
            apm.process_reverse_stream(self._frame(silence))
            f = self._frame(x[i:i + self._chunk])
            apm.process_stream(f)
            out.append(np.frombuffer(bytes(f._data), np.int16).astype(np.float32))
        y = np.concatenate(out)
        size = 1 << int(np.ceil(np.log2(2 * len(y))))
        c = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x[:len(y)], size)), size)
        return int(np.argmax(c[: sr // 20]))                     # search 0-50 ms

    def stats(self) -> dict:
        return {"backend": self.name, "delay_hint_ms": self._delay_ms, "blocks": self._blocks,
                **{k: v for k, v in self._opts.items() if k != "echo_cancellation"}}


class HybridEchoCanceller:
    """The numpy linear canceller (no suppressor) feeding WebRTC AEC3.

    The linear stage removes ~30 dB of echo transparently, so AEC3's
    suppressor has much less to do and leaves a soft-spoken user's barge-in
    intact (detected in ~0.46 s where AEC3 alone misses it, with the user
    passed at -0.2 dB instead of -3.5 dB). On the 30-minute soak it had one
    false barge-in where AEC3 alone had none."""

    name = "hybrid"

    def __init__(self, sample_rate: int = 16000, *, noise_suppression: bool = False,
                 auto_gain_control: bool = False) -> None:
        self.sample_rate = sample_rate
        self.linear = NumpyEchoCanceller(sample_rate, suppression=False)
        self.webrtc = WebRTCEchoCanceller(sample_rate, noise_suppression=noise_suppression,
                                          auto_gain_control=auto_gain_control)
        self._lag = self.linear.latency
        self._ref_tail = np.zeros(self._lag, np.float32)

    def process(self, mic, ref):
        ref = np.asarray(ref, np.float32)
        y = self.linear.process(mic, ref)
        # delay the reference by the linear stage's latency so it lines up with y
        r = np.concatenate([self._ref_tail, ref])
        self._ref_tail = r[len(r) - self._lag:] if self._lag else self._ref_tail
        return self.webrtc.process(y, r[:len(ref)])

    @property
    def latency(self) -> int:
        return self._lag + self.webrtc.latency

    def reset(self) -> None:
        self.linear.reset()
        self.webrtc.reset()
        self._ref_tail = np.zeros(self._lag, np.float32)

    def stats(self) -> dict:
        return {"backend": self.name, "linear": self.linear.stats(), "webrtc": self.webrtc.stats()}


class WarmupGuard:
    """Half duplex until the canceller has learned the echo path.

    An adaptive canceller removes little echo during its first second or so
    of far-end audio (and the bulk-delay estimator needs a few windows), so a
    VAD would hear the device's own voice and trigger a barge-in. Until
    ``warmup_s`` of far-end activity has been processed since the last reset,
    microphone audio is muted while the far end is active (plus
    ``hangover_s`` for the room's echo tail). After that the canceller's
    output passes through untouched. The learned state persists across
    replies, so this only affects the start of a session.
    """

    def __init__(self, aec, *, warmup_s: float = 2.0, hangover_s: float = 0.3,
                 threshold: float = 1e-4) -> None:
        self.aec = aec
        self.name = aec.name
        self.sample_rate = aec.sample_rate
        self.warmup = int(warmup_s * aec.sample_rate)
        self.hangover = int(hangover_s * aec.sample_rate)
        self.threshold = threshold
        self.latency = getattr(aec, "latency", 0)
        self.reset_guard()

    def reset_guard(self) -> None:
        self._far_samples = 0
        self._since_far = 10 ** 9
        self.muted_samples = 0

    def reset(self) -> None:
        self.aec.reset()
        self.reset_guard()

    @property
    def warming_up(self) -> bool:
        return self._far_samples < self.warmup

    def process(self, mic, ref):
        out = self.aec.process(mic, ref)
        n = len(ref)
        active = n and float(np.mean(np.square(ref))) > self.threshold
        if active:
            self._far_samples += n
            self._since_far = 0
        else:
            self._since_far += n
        if self.warming_up and (active or self._since_far < self.hangover + self.latency):
            self.muted_samples += n
            return comfort_noise(len(out), out)
        return out

    def stats(self) -> dict:
        return {**self.aec.stats(), "warming_up": self.warming_up,
                "far_end_heard_s": round(self._far_samples / self.sample_rate, 2),
                "muted_s": round(self.muted_samples / self.sample_rate, 2)}


def create_echo_canceller(backend: str, sample_rate: int, *, noise_suppression: bool = False,
                          auto_gain_control: bool = False,
                          warmup_s: float = 0.0) -> EchoCanceller:
    """Build the configured canceller. ``auto`` = WebRTC when installed, else numpy."""
    if backend not in BACKENDS + EVAL_ONLY_BACKENDS:
        raise ValueError(f"aec must be one of {BACKENDS}, got {backend!r}")
    if backend == "auto":
        backend = "webrtc" if webrtc_available() else "numpy"
    if backend == "none":
        return NullEchoCanceller(sample_rate)
    if backend == "webrtc":
        aec = WebRTCEchoCanceller(sample_rate, noise_suppression=noise_suppression,
                                  auto_gain_control=auto_gain_control)
    elif backend == "hybrid":
        aec = HybridEchoCanceller(sample_rate, noise_suppression=noise_suppression,
                                  auto_gain_control=auto_gain_control)
    elif backend == "dtln":
        from openvox.audio.duplex.dtln import DTLNEchoCanceller
        aec = DTLNEchoCanceller(sample_rate)
    elif backend == "hybrid-dtln":
        from openvox.audio.duplex.dtln import LinearThenDTLN
        aec = LinearThenDTLN(sample_rate)
    else:
        if noise_suppression or auto_gain_control:
            log.warning("noise suppression / AGC need the WebRTC backend; numpy AEC ignores them")
        aec = NumpyEchoCanceller(sample_rate)
    return WarmupGuard(aec, warmup_s=warmup_s) if warmup_s > 0 else aec
