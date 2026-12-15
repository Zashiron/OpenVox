import logging
import os

import numpy as np

from openvox.tts.backend import TTSBackend, TTSResult
from openvox.tts.models import ensure_assets

log = logging.getLogger(__name__)

_dll_dir_handles: list = []

def _prepare_cuda_libs(ort) -> None:
    """Make onnxruntime-gpu's CUDA/cuDNN/cuFFT DLLs loadable at runtime.

    The nvidia-*-cu12 pip wheels (the [tts-gpu] extra) install their DLLs under
    ``site-packages/nvidia/<lib>/bin``. onnxruntime's ``preload_dlls`` loads the
    core CUDA/cuDNN DLLs, but cuDNN lazily loads sublibraries and cuFFT is a
    separate library — the OS loader resolves those via the DLL search path.
    Add every nvidia wheel bin dir to that path (Windows) so a CUDA session can
    both build and run. Best-effort and harmless when the wheels or the API are
    absent (e.g. the CPU-only [tts] install).
    """
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    try:
        import glob
        import nvidia
        base = list(nvidia.__path__)[0]
    except Exception:
        return
    bindirs = glob.glob(os.path.join(base, "*", "bin"))
    if not bindirs:
        return
    if hasattr(os, "add_dll_directory"):
        for bindir in bindirs:
            try:
                _dll_dir_handles.append(os.add_dll_directory(bindir))
            except OSError:
                pass
    # cuDNN loads its sublibraries (cudnn_engines_*, etc.) and cuFFT by name via
    # the OS search path, which add_dll_directory does not cover — prepend the
    # wheel bin dirs to PATH so those resolve.
    os.environ["PATH"] = os.pathsep.join(bindirs) + os.pathsep + os.environ.get("PATH", "")

def _choose_provider(device: str, available: list[str]) -> str:
    """Pick the ONNX execution provider to request.

    Only request the CUDA provider when onnxruntime actually offers it —
    otherwise onnxruntime prints a warning and silently falls back to CPU. A
    CPU-only onnxruntime (the default wheel) advertises only Azure + CPU, so a
    blind CUDA request there is noisy and misleading. Returns a provider that
    is guaranteed to be in `available`.
    """
    if device in ("cuda", "auto") and "CUDAExecutionProvider" in available:
        return "CUDAExecutionProvider"
    return "CPUExecutionProvider"

_TUNE_TEXT = ("The quick brown fox jumps over the lazy dog.",
              "Please set a timer for fifteen minutes and remind me to call Sarah.")
# the GPU must beat the CPU clearly: it is shared with Whisper and the CPU is not
_GPU_MARGIN = 1.15


def _provider_tuning_key(ort) -> str:
    from openvox.core.devices import device_signature
    return (f"{device_signature('cuda')}+{device_signature('cpu')}|ort-{ort.__version__}"
            f"|kokoro-v1.0|provider")


def _auto_provider(ort, model_path: str, voices_path: str) -> str | None:
    """CUDA or CPU for ``device="auto"``, measured once and cached."""
    from openvox.core.devices import load_tuning, save_tuning
    key = _provider_tuning_key(ort)
    entry = load_tuning().get(key)
    if isinstance(entry, dict) and entry.get("best"):
        return entry["best"]
    import time
    from kokoro_onnx import Kokoro
    rtf = {}
    try:
        for prov in ("CPUExecutionProvider", "CUDAExecutionProvider"):
            k = Kokoro.from_session(ort.InferenceSession(model_path, providers=[prov]), voices_path)
            k.create("Warm up.", voice="af_heart", speed=1.0, lang="en-us")
            t0, audio_s = time.perf_counter(), 0.0
            for text in _TUNE_TEXT:
                samples, sr = k.create(text, voice="af_heart", speed=1.0, lang="en-us")
                audio_s += len(samples) / sr
            rtf[prov] = audio_s / (time.perf_counter() - t0)
            del k
    except Exception as exc:              # an optimisation, never fatal
        log.warning("Could not compare Kokoro on CPU and GPU (%s); using the GPU.", exc)
        return None
    best = ("CUDAExecutionProvider"
            if rtf["CUDAExecutionProvider"] >= _GPU_MARGIN * rtf["CPUExecutionProvider"]
            else "CPUExecutionProvider")
    log.info("Kokoro speed: CPU %.1fx, GPU %.1fx real time; using %s.",
             rtf["CPUExecutionProvider"], rtf["CUDAExecutionProvider"], best)
    try:
        save_tuning(key, {"best": best, "cpu_rtf": round(rtf["CPUExecutionProvider"], 2),
                          "cuda_rtf": round(rtf["CUDAExecutionProvider"], 2)})
    except OSError:
        pass
    return best


_VOICE_LANG_PREFIX = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}


def voice_language(voice: str) -> str:
    """Infer Kokoro language code from voice prefix (e.g. ``af_heart`` -> ``en-us``)."""
    if voice:
        prefix = voice[0].lower()
        if prefix in _VOICE_LANG_PREFIX:
            return _VOICE_LANG_PREFIX[prefix]
    return "en-us"


class KokoroBackend(TTSBackend):
    def __init__(self, device: str = "cuda", *, language: str | None = None) -> None:
        model_path, voices_path = ensure_assets()
        self._language = language
        self._kokoro = self._load(model_path, voices_path, device)

    def capabilities(self) -> dict:
        return {
            "languages": sorted(set(_VOICE_LANG_PREFIX.values())),
            "sample_rate": 24000,
            "streaming": "segment",
            "speed_range": (0.5, 2.0),
            "ssml_subset": ["break", "prosody", "say-as"],
        }

    def _load(self, model_path: str, voices_path: str, device: str):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        # Quiet onnxruntime's non-error logging — the CUDA provider emits benign
        # performance notices (Memcpy nodes, CPU-assigned shape ops) at WARNING
        # level. Genuine ERROR/FATAL messages still surface.
        try:
            ort.set_default_logger_severity(3)  # 3 = ERROR
        except Exception:
            pass

        # onnxruntime-gpu needs the CUDA 12 / cuDNN 9 / cuFFT runtime DLLs on the
        # load path (see _prepare_cuda_libs) before a CUDA session can build/run.
        if device in ("cuda", "auto"):
            _prepare_cuda_libs(ort)

        provider = _choose_provider(device, ort.get_available_providers())
        if device == "cuda" and provider != "CUDAExecutionProvider":   # explicit request only
            log.info(
                "CUDA execution provider not available in onnxruntime; using CPU. "
                "Install onnxruntime-gpu (or kokoro-onnx[gpu]) for GPU acceleration."
            )
        if device == "auto" and provider == "CUDAExecutionProvider":
            # The GPU is not always faster for Kokoro: several of its operators
            # run on CPU under the CUDA provider, and the copies can cost more
            # than the GPU saves (a 4 GB T1200 is ~1.6x slower than its CPU).
            # Measure once per CPU+GPU pair and cache the winner.
            provider = _auto_provider(ort, model_path, voices_path) or provider
        os.environ["ONNX_PROVIDER"] = provider
        try:
            return Kokoro(model_path, voices_path)
        except Exception as exc:
            if provider == "CPUExecutionProvider":
                raise
            log.warning("GPU backend load failed (%s: %s); falling back to CPU.",
                        type(exc).__name__, exc)
            os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
            return Kokoro(model_path, voices_path)

    def synthesize(self, text: str, voice: str, speed: float, *,
                   language: str | None = None) -> TTSResult:
        lang = language or self._language or voice_language(voice)
        samples, sample_rate = self._kokoro.create(
            text, voice=voice, speed=speed, lang=lang)
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        return TTSResult(audio=audio, sample_rate=int(sample_rate))

    def get_voices(self) -> list[str]:
        return self._kokoro.get_voices()
