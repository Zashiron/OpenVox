import dataclasses
import logging
import os

import numpy as np

from openvox.enhance.config import EnhanceConfig
from openvox.enhance.resemble_backend import ResembleEnhanceBackend
from openvox.enroll.prep import estimate_snr_db
from openvox.tts.backend import TTSResult

log = logging.getLogger(__name__)


class EnhanceEngine:
    def __init__(self, device: str | None = None, denoise_only: bool | None = None,
                 config: EnhanceConfig | None = None, *, backend=None) -> None:
        cfg = dataclasses.replace(config) if config is not None else EnhanceConfig()
        if device is not None:
            cfg.device = device
        if denoise_only is not None:
            cfg.denoise_only = denoise_only
        self._config = cfg
        self._backend = backend if backend is not None else ResembleEnhanceBackend(cfg)

    def enhance(self, audio: np.ndarray, sample_rate: int, *,
                only_if_better: bool | None = None) -> TTSResult:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            raise ValueError("audio must be a non-empty array")
        if arr.ndim == 2 and min(arr.shape) <= 8:       # (n, ch) or (ch, n): downmix
            arr = arr.mean(axis=int(np.argmin(arr.shape)))
        if arr.ndim != 1:
            raise ValueError(f"audio must be mono (1-D), got shape {arr.shape}")
        if not isinstance(sample_rate, (int, np.integer)) or not 8000 <= int(sample_rate) <= 192000:
            raise ValueError(f"sample_rate must be an integer in [8000, 192000], got {sample_rate!r}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("audio contains NaN or infinite samples")
        in_sr = int(sample_rate)
        in_arr = np.ascontiguousarray(arr)
        res = self._backend.enhance(in_arr, in_sr)
        out_arr = np.asarray(res.audio, dtype=np.float32).reshape(-1)
        if out_arr.size == 0 or not np.all(np.isfinite(out_arr)):
            raise RuntimeError("speech enhancement returned invalid audio")
        if not 8000 <= int(res.sample_rate) <= 192000:
            raise RuntimeError(f"speech enhancement returned invalid sample_rate {res.sample_rate!r}")
        in_dur = len(in_arr) / in_sr
        out_dur = len(out_arr) / int(res.sample_rate)
        if in_dur > 0 and (out_dur / in_dur) < 0.05:
            raise RuntimeError(f"speech enhancement truncated audio ({out_dur:.3f}s vs {in_dur:.3f}s)")

        check_better = self._config.only_if_better if only_if_better is None else only_if_better
        if check_better:
            snr_before = estimate_snr_db(in_arr, in_sr)
            snr_after = estimate_snr_db(out_arr, int(res.sample_rate))
            if snr_after + 0.5 < snr_before:
                log.info("Keeping original audio: SNR %.1f dB vs enhanced %.1f dB.",
                         snr_before, snr_after)
                return TTSResult(audio=in_arr, sample_rate=in_sr)
        return TTSResult(audio=out_arr, sample_rate=int(res.sample_rate))

    def enhance_file(self, path: str, *, only_if_better: bool | None = None) -> TTSResult:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"audio file not found: {path}")
        if os.path.getsize(path) == 0:
            raise ValueError(f"audio file is empty: {path}")
        from openvox.audio.hal.adapters import decode_file
        audio, sr = decode_file(path)
        return self.enhance(audio, sr, only_if_better=only_if_better)

    def close(self) -> None:
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()
