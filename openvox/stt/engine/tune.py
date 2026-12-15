"""Measure which Whisper compute type is fastest on this machine.

The best precision is hardware-specific: on datacenter GPUs float16 usually
wins, but on some laptop GPUs float32 or int8_float32 is several times
faster. :func:`tune_whisper` times every candidate the goal allows on a short
speech clip and records the winner in the tuning cache, which the automatic
precision choice then uses (see :mod:`openvox.core.devices`).
"""
from __future__ import annotations

import gc
import logging
import os
import statistics
import time

import numpy as np

from openvox.core.devices import (choose_compute_type, estimate_whisper_mb, goal_candidates,
                                  gpu_info, resolve_device, save_tuning,
                                  supported_compute_types, tuning_key)

log = logging.getLogger(__name__)
CALIBRATION_WAV = os.path.join(os.path.dirname(__file__), "..", "assets", "calibration.wav")


def calibration_audio(seconds: float = 5.0) -> np.ndarray:
    """The packaged speech clip at 16 kHz, looped to ``seconds``."""
    from openvox.audio.hal.adapters import decode_file
    from openvox.audio.resample import resample
    audio, sr = decode_file(os.path.abspath(CALIBRATION_WAV))
    if sr != 16000:
        audio = resample(audio, sr, 16000)
    reps = int(np.ceil(seconds * 16000 / len(audio)))
    return np.tile(audio, reps)[:int(seconds * 16000)]


def tune_whisper(model: str, device: str = "auto", goal: str = "speed", *,
                 repeat: int = 3, seconds: float = 5.0, save: bool = True) -> dict:
    """Time each allowed compute type for ``model``; return (and cache) the report."""
    from openvox.stt.engine.faster_whisper_backend import FasterWhisperBackend
    dev = resolve_device(device)
    gpu = gpu_info(refresh=True) if dev == "cuda" else None
    candidates = goal_candidates(dev, goal, supported_compute_types(dev))
    free = gpu.free_mb if gpu else None
    if free is not None:
        fitting = [ct for ct in candidates if estimate_whisper_mb(model, ct) <= free]
        candidates = fitting or candidates[:1]
    audio = calibration_audio(seconds)
    results: dict[str, dict] = {}
    t_start = time.perf_counter()
    for ct in candidates:
        backend = None
        try:
            backend = FasterWhisperBackend(model=model, device=dev, compute_type=ct,
                                           autotune="off")
            if backend.device != dev:                 # fell back to CPU: not a GPU result
                raise RuntimeError(f"{ct} could not run on {dev}")
            for _ in range(2):                        # warm-up: kernels, clocks, caches
                backend.transcribe(audio, 16000, "en", word_timestamps=False)
            times = []
            for _ in range(repeat):
                t0 = time.perf_counter()
                backend.transcribe(audio, 16000, "en", word_timestamps=True)
                times.append(time.perf_counter() - t0)
            results[ct] = {"median_ms": round(1000 * statistics.median(times), 1),
                           "min_ms": round(1000 * min(times), 1)}
        except Exception as exc:
            results[ct] = {"error": f"{type(exc).__name__}: {exc}"}
            log.info("precision %s on %s failed: %s", ct, dev, exc)
        finally:
            del backend
            gc.collect()
    timed = {ct: r for ct, r in results.items() if "median_ms" in r}
    if not timed:
        fallback = choose_compute_type(dev, model=model, goal=goal, tuned=False)
        return {"device": dev, "model": model, "goal": goal, "best": None,
                "fallback": fallback.compute_type, "results": results}
    best = min(timed, key=lambda ct: timed[ct]["median_ms"])
    entry = {"best": best, "results": results, "device": dev, "model": model, "goal": goal,
             "gpu": gpu.name if gpu else None, "audio_s": seconds,
             "tuned_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "tuning_s": round(time.perf_counter() - t_start, 1)}
    if save:
        save_tuning(tuning_key(dev, model, goal, gpu), entry)
    return entry
