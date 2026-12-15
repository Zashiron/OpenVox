"""Benchmark harness (spec section 14).

Each benchmark returns a dict of metrics or raises :class:`Skip` with the
reason it cannot run here (missing package or model). Results are written as
JSON so runs can be compared across commits and machines.
"""
from __future__ import annotations

import os
import platform
import statistics
import sys
import threading
import time
from typing import Callable

import numpy as np

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "stt", "fixtures",
                       "hello_world.wav")


class Skip(Exception):
    pass


def _timeit(fn: Callable, repeat: int) -> list[float]:
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _summary(samples: list[float]) -> dict:
    s = sorted(samples)
    return {"median_ms": round(1000 * statistics.median(s), 2),
            "p90_ms": round(1000 * s[min(len(s) - 1, int(0.9 * len(s)))], 2),
            "min_ms": round(1000 * s[0], 2), "n": len(s)}


def _speech(seconds: float) -> tuple[np.ndarray, int]:
    """The repository's spoken fixture, looped to ``seconds`` (16 kHz)."""
    from openvox.audio.hal.adapters import decode_file
    path = os.path.abspath(FIXTURE)
    if not os.path.isfile(path):
        raise Skip(f"speech fixture missing: {path}")
    audio, sr = decode_file(path)
    if sr != 16000:
        from openvox.audio.resample import resample
        audio, sr = resample(audio, sr, 16000), 16000
    reps = int(np.ceil(seconds * sr / len(audio)))
    return np.tile(audio, reps)[:int(seconds * sr)], sr


# ------------------------------------------------------------------ benchmarks

def bench_resample(args) -> dict:
    from openvox.audio.resample import resample
    x = np.random.default_rng(0).standard_normal(48000 * 10).astype(np.float32)
    out = {}
    for src, dst in [(48000, 16000), (44100, 16000), (16000, 24000)]:
        xs = x[:src * 10]
        t = _timeit(lambda: resample(xs, src, dst), args.repeat)
        out[f"{src}->{dst}"] = {**_summary(t), "x_realtime": round(10.0 / statistics.median(t), 1)}
    return out


def bench_capture_bus(args) -> dict:
    """Frames/s through the bus with three readers (one resampling)."""
    from openvox.audio.bus import CaptureBus
    from openvox.audio.hal.adapters import ArrayCapture
    from openvox.audio.types import AudioFormat
    seconds = 60
    dev = ArrayCapture(np.zeros(48000 * seconds, dtype=np.float32), 48000)
    bus = CaptureBus(dev, AudioFormat(48000), frame_ms=20, buffer_s=seconds + 1,
                     reader_lag_s=seconds + 1)
    t0 = time.perf_counter()
    bus.start()
    readers = [bus.reader("a", history_s=seconds), bus.reader("b", history_s=seconds),
               bus.reader("stt", sample_rate=16000, history_s=seconds)]
    counts = {}

    def drain(r):
        counts[r.name] = sum(1 for _ in r)

    threads = [threading.Thread(target=drain, args=(r,)) for r in readers]
    for th in threads:
        th.start()
    for th in threads:
        th.join(60)
    elapsed = time.perf_counter() - t0
    bus.stop()
    return {"audio_s": seconds, "wall_s": round(elapsed, 3),
            "x_realtime": round(seconds / elapsed, 1), "frames_per_reader": counts}


def bench_stt(args) -> dict:
    try:
        from openvox.stt.engine.faster_whisper_backend import FasterWhisperBackend
    except ImportError as exc:
        raise Skip(f"faster-whisper not installed ({exc})")
    t0 = time.perf_counter()
    try:
        from openvox.stt.config import Config
        # the engine's own default compute type (float16, mapped to int8 on CPU)
        backend = FasterWhisperBackend(model=args.stt_model, device=args.device,
                                       compute_type=args.compute_type or Config().compute_type,
                                       precision_goal=args.precision_goal, autotune="off")
    except Exception as exc:
        raise Skip(f"could not load Whisper {args.stt_model!r}: {exc}")
    load_s = time.perf_counter() - t0
    audio, sr = _speech(5.0)
    backend.transcribe(audio, sr, "en", word_timestamps=False)       # warm-up
    final = _timeit(lambda: backend.transcribe(audio, sr, "en", word_timestamps=True),
                    args.repeat)
    window, _ = _speech(2.0)
    partial = _timeit(lambda: backend.transcribe(window, sr, "en", word_timestamps=False),
                      args.repeat)
    return {
        "model": args.stt_model, "device": getattr(backend, "device", args.device),
        "compute_type": getattr(backend, "compute_type", None),
        "precision_reason": getattr(backend, "precision_reason", None),
        "load_s": round(load_s, 2),
        # the final pass runs as soon as the endpoint is detected, so its
        # duration is the end-of-speech -> FinalResult latency (excluding the
        # min_silence_ms the detector waits for)
        "final_latency_5s_utterance": _summary(final),
        "final_rtf": round(statistics.median(final) / 5.0, 3),
        "partial_pass_2s_window": _summary(partial),
    }


def bench_stt_precision(args) -> dict:
    """Every compute type the device supports, side by side, so the automatic
    choice can be checked against measurements on this machine."""
    try:
        from openvox.stt.engine.faster_whisper_backend import FasterWhisperBackend
    except ImportError as exc:
        raise Skip(f"faster-whisper not installed ({exc})")
    from openvox.core.devices import resolve_device, supported_compute_types, choose_compute_type
    device = resolve_device(args.device)
    types = sorted(supported_compute_types(device) or [])
    if not types:
        raise Skip(f"cannot list compute types for {device}")
    audio, sr = _speech(5.0)
    ref = None
    out = {"device": device, "model": args.stt_model,
           "auto_speed": choose_compute_type(device, model=args.stt_model).compute_type,
           "auto_accuracy": choose_compute_type(device, model=args.stt_model,
                                                goal="accuracy").compute_type,
           "by_type": {}}
    for ct in types:
        try:
            b = FasterWhisperBackend(model=args.stt_model, device=device, compute_type=ct,
                                     autotune="off")
            b.transcribe(audio, sr, "en", word_timestamps=False)
            text = None

            def once():
                nonlocal text
                text = b.transcribe(audio, sr, "en", word_timestamps=True).text
            t = _timeit(once, args.repeat)
            ref = ref or text
            out["by_type"][ct] = {**_summary(t), "rtf": round(statistics.median(t) / 5.0, 3),
                                  "same_text_as_first": text == ref}
            del b
        except Exception as exc:
            out["by_type"][ct] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def bench_tts(args) -> dict:
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError as exc:
        raise Skip(f"kokoro-onnx not installed ({exc})")
    from openvox.audio.hal.adapters import MemoryPlayback
    from openvox.core.runtime import Runtime
    from openvox.core.config import load_config

    first: list[float] = []

    class Probe(MemoryPlayback):
        def write(self, samples):
            if not self.chunks:
                first.append(time.perf_counter())
            super().write(samples)

    cfg = load_config(overrides={"tts": {"device": "cuda" if args.device == "cuda" else "cpu"}})
    with Runtime(cfg, playback_factory=Probe) as rt:
        t0 = time.perf_counter()
        try:
            tts = rt.tts()
        except Exception as exc:
            raise Skip(f"could not load Kokoro: {exc}")
        load_s = time.perf_counter() - t0
        tts.say_stream("Warm up.").wait(60)
        ttfa, cancel = [], []
        for _ in range(args.repeat):
            first.clear()
            t0 = time.perf_counter()
            h = tts.say_stream("The quick brown fox jumps over the lazy dog. "
                               "This second sentence keeps the player busy.")
            while not first and not h.done:
                time.sleep(0.001)
            if first:
                ttfa.append(first[0] - t0)
            t1 = time.perf_counter()
            h.stop()
            while not h.done:
                time.sleep(0.001)
            cancel.append(time.perf_counter() - t1)
    return {"load_s": round(load_s, 2), "time_to_first_audio": _summary(ttfa) if ttfa else None,
            "cancellation_latency": _summary(cancel)}


BENCHMARKS = {"resample": bench_resample, "capture_bus": bench_capture_bus,
              "stt": bench_stt, "tts": bench_tts, "stt_precision": bench_stt_precision}
DEFAULT = ("resample", "capture_bus", "stt", "tts")      # stt_precision is opt-in (slow)


def run(args) -> dict:
    names = args.only or list(DEFAULT)
    results = {}
    for name in names:
        fn = BENCHMARKS[name]
        t0 = time.perf_counter()
        try:
            results[name] = {"status": "ok", **fn(args)}
        except Skip as exc:
            results[name] = {"status": "skipped", "reason": str(exc)}
        except Exception as exc:      # report, keep going
            results[name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        results[name]["bench_wall_s"] = round(time.perf_counter() - t0, 2)
    import openvox
    return {"openvox": openvox.__version__, "python": sys.version.split()[0],
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "repeat": args.repeat,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results}
