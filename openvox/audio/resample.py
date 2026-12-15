"""Band-limited sample-rate conversion (pure numpy, polyphase FIR).

``resample(x, src, dst)`` converts a whole signal; :class:`StreamResampler`
converts a stream block by block and produces exactly the same samples as
the batch call on the concatenated input (no seams at block boundaries).

The filter is a Kaiser-windowed sinc low-pass at the lower of the two Nyquist
frequencies, evaluated in polyphase form so the cost is
``taps_per_phase`` multiply-adds per output sample regardless of the ratio.
"""
from __future__ import annotations

from functools import lru_cache
from math import ceil, gcd

import numpy as np

_ZERO_CROSSINGS = 12      # filter half-length, in zero crossings of the sinc
_KAISER_BETA = 8.0        # ~80 dB stopband
_BLOCK = 32768            # outputs per vectorized block (bounds memory)


@lru_cache(maxsize=32)
def _design(src: int, dst: int):
    g = gcd(src, dst)
    up, down = dst // g, src // g
    m = max(up, down)
    core = 2 * _ZERO_CROSSINGS * m + 1        # odd length: integer group delay
    delay = core // 2
    fc = 0.5 / m                              # cutoff, cycles per upsampled sample
    n = np.arange(core) - delay
    h = 2 * fc * np.sinc(2 * fc * n) * np.kaiser(core, _KAISER_BETA)
    h *= up / h.sum()                         # unity DC gain after zero-stuffing by `up`
    taps = ceil(core / up)                    # taps per polyphase branch
    h = np.concatenate([h, np.zeros(taps * up - core)])
    phases = np.stack([h[p::up] for p in range(up)]).astype(np.float64)   # [p, j] = h[p + j*up]
    return up, down, taps, phases, delay


def _outputs(x: np.ndarray, x_start: int, n0: int, n1: int,
             up: int, down: int, taps: int, phases: np.ndarray, delay: int) -> np.ndarray:
    """Output samples n0..n1-1 from input window ``x`` whose first sample has
    absolute index ``x_start`` (samples outside the window count as zero)."""
    out = np.empty(n1 - n0, dtype=np.float64)
    j = np.arange(taps)
    for b0 in range(n0, n1, _BLOCK):
        b1 = min(n1, b0 + _BLOCK)
        m = np.arange(b0, b1, dtype=np.int64) * down + delay
        i = m // up
        p = m % up
        idx = i[:, None] - j[None, :] - x_start
        valid = (idx >= 0) & (idx < len(x))
        gathered = np.where(valid, x[np.clip(idx, 0, max(len(x) - 1, 0))] if len(x) else 0.0, 0.0)
        out[b0 - n0:b1 - n0] = np.einsum("nj,nj->n", phases[p], gathered)
    return out


def _n_out(n_in: int, up: int, down: int) -> int:
    return -(-n_in * up // down)              # ceil


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample a mono signal from ``src_rate`` to ``dst_rate`` (float32 out)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError("resample expects mono (1-D) audio")
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be > 0")
    if src_rate == dst_rate or len(x) == 0:
        return x.copy()
    up, down, taps, phases, delay = _design(int(src_rate), int(dst_rate))
    y = _outputs(x.astype(np.float64), 0, 0, _n_out(len(x), up, down),
                 up, down, taps, phases, delay)
    return y.astype(np.float32)


class StreamResampler:
    """Stateful resampler for block-by-block streams.

    Call :meth:`process` with each input block and :meth:`flush` at the end;
    the concatenated outputs equal ``resample(concatenated_input)``.
    Latency is about ``taps_per_phase / 2`` input samples.
    """

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.src_rate, self.dst_rate = int(src_rate), int(dst_rate)
        self._identity = self.src_rate == self.dst_rate
        if not self._identity:
            self._up, self._down, self._taps, self._phases, self._delay = _design(
                self.src_rate, self.dst_rate)
        self._buf = np.zeros(0, dtype=np.float64)
        self._buf_start = 0          # absolute input index of _buf[0]
        self._n_in = 0               # total input samples received
        self._n_next = 0             # next output index to produce

    def process(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32)
        if self._identity:
            return block.copy()
        self._buf = np.concatenate([self._buf, block.astype(np.float64)])
        self._n_in += len(block)
        # output n needs input up to index (n*down + delay)//up
        last_ready = (self._n_in * self._up - 1 - self._delay) // self._down
        n1 = max(self._n_next, last_ready + 1)
        return self._emit(n1)

    def flush(self) -> np.ndarray:
        """Emit the remaining outputs (treating further input as silence)."""
        if self._identity:
            return np.zeros(0, dtype=np.float32)
        return self._emit(_n_out(self._n_in, self._up, self._down))

    def _emit(self, n1: int) -> np.ndarray:
        n0 = self._n_next
        if n1 <= n0:
            return np.zeros(0, dtype=np.float32)
        y = _outputs(self._buf, self._buf_start, n0, n1, self._up, self._down,
                     self._taps, self._phases, self._delay)
        self._n_next = n1
        # keep only the input history future outputs can still reach
        keep_from = (n1 * self._down + self._delay) // self._up - self._taps + 1
        drop = max(0, min(len(self._buf), keep_from - self._buf_start))
        if drop:
            self._buf = self._buf[drop:]
            self._buf_start += drop
        return y.astype(np.float32)
