import os

# On Windows without Developer Mode, huggingface_hub falls back to symlinks that
# ctranslate2 cannot open ("Unable to open file 'model.bin'"). Forcing real file
# copies keeps model loading robust across platforms. Must be set before the
# faster_whisper (and thus huggingface_hub) import below.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

from openvox._paths import apply_offline_env, offline_mode

apply_offline_env()

import logging

import numpy as np
from faster_whisper import WhisperModel

from openvox.core.devices import PrecisionChoice, choose_compute_type, resolve_device
from openvox.stt.engine.backend import StreamingBackend, BackendResult
from openvox.stt.events import WordTiming
from openvox.stt.models import resolve_model, download_root

log = logging.getLogger(__name__)

# Substrings of errors that mean "this device/precision can't run here", as
# opposed to a missing/corrupt model or a bad argument, which a CPU retry
# would only obscure.
_DEVICE_ERROR_HINTS = ("cuda", "cudnn", "cublas", "gpu", "device", "driver",
                       "compute type", "compute_type", "float16", "out of memory")



def _is_device_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(h in msg for h in _DEVICE_ERROR_HINTS)


class FasterWhisperBackend(StreamingBackend):
    def __init__(self, model: str = "distil-large-v3",
                 device: str = "auto", compute_type: str = "auto",
                 precision_goal: str = "speed", autotune: str = "gpu") -> None:
        """``device``: "auto" (GPU when CTranslate2 can use one), "cuda" or "cpu".
        ``compute_type``: "auto" picks per device (int8 on CPU; float16 on a
        GPU, or int8_float16 when GPU memory is short); an explicit value is
        used when the device supports it. The effective choice and its reason
        are on ``self.device``, ``self.compute_type``, ``self.precision_reason``.

        ``autotune``: with an automatic compute type and no measurement yet
        for this hardware/model/goal, "gpu" (default) measures every candidate
        precision once on first GPU use and caches the winner (the fastest
        precision differs between GPUs); "always" also tunes on CPU; "off"
        uses heuristics only."""
        if autotune not in ("off", "gpu", "always"):
            raise ValueError("autotune must be 'off', 'gpu' or 'always'")
        model_id = resolve_model(model)
        # the verified model store first; sovereign mode uses nothing else
        from openvox.core.policy import is_sovereign
        from openvox.models.local import installed_path, require_in_store, whisper_id
        stored = installed_path(whisper_id(model))
        if stored is None and is_sovereign():
            require_in_store(whisper_id(model), f"Whisper {model!r}")
        self.model_path = stored
        dev = resolve_device(device)
        auto = (compute_type or "auto").lower() in ("auto", "default")
        if auto and precision_goal != "accuracy" and (
                autotune == "always" or (autotune == "gpu" and dev == "cuda")):
            from openvox.core.devices import lookup_tuned
            if lookup_tuned(dev, model, precision_goal) is None:
                from openvox.stt.engine.tune import tune_whisper
                log.info("Measuring Whisper precisions for %s on %s (one-time)...", model, dev)
                try:
                    tune_whisper(model, dev, precision_goal)
                except Exception as exc:          # tuning is an optimisation, never fatal
                    log.warning("Precision tuning failed (%s); using heuristics.", exc)
        choice = choose_compute_type(dev, compute_type, model=model, goal=precision_goal)
        if stored is not None:
            model_id = stored                     # a local directory: no hub lookup at all
            kwargs = dict(local_files_only=True)
        else:
            kwargs = dict(download_root=download_root(), local_files_only=offline_mode())
        try:
            self._model = WhisperModel(model_id, device=dev,
                                       compute_type=choice.compute_type, **kwargs)
        except Exception as exc:
            if dev == "cpu" or not _is_device_error(exc):
                raise
            cpu = choose_compute_type("cpu", "auto", goal=precision_goal)
            log.warning(
                "Could not run '%s' on %s/%s (%s: %s); falling back to CPU %s.",
                model_id, dev, choice.compute_type, type(exc).__name__, exc, cpu.compute_type,
            )
            try:
                self._model = WhisperModel(model_id, device="cpu",
                                           compute_type=cpu.compute_type, **kwargs)
            except Exception as cpu_exc:
                raise cpu_exc from exc
            choice = PrecisionChoice("cpu", cpu.compute_type,
                                     f"GPU failed ({type(exc).__name__}); {cpu.reason}")
        self.device = choice.device
        self.compute_type = choice.compute_type
        self.precision_reason = choice.reason
        log.info("Whisper %s on %s/%s (%s)", model, self.device, self.compute_type, choice.reason)

    def capabilities(self) -> dict:
        return {
            "sample_rates": [16000],
            "languages": ["multilingual"],
            "word_timestamps": True,
            "language_detection": True,
            "hotwords": True,
            "cancellation": True,
        }

    def transcribe(self, audio: np.ndarray, sample_rate: int,
                   language: str | None, word_timestamps: bool, *,
                   cancel=None, hotwords: str | None = None,
                   initial_prompt: str | None = None) -> BackendResult:
        if sample_rate != 16000:
            raise ValueError(f"FasterWhisperBackend expects 16000 Hz audio, got {sample_rate}")
        if cancel is not None:
            cancel.raise_if_cancelled()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        kwargs = dict(language=language, word_timestamps=word_timestamps, beam_size=1)
        if hotwords:
            kwargs["hotwords"] = hotwords
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        segments, info = self._model.transcribe(audio, **kwargs)
        text_parts: list[str] = []
        words: list[WordTiming] = []
        logprobs: list[float] = []
        no_speech_probs: list[float] = []
        for seg in segments:
            if cancel is not None:
                cancel.raise_if_cancelled()
            text_parts.append(seg.text)
            if hasattr(seg, "avg_logprob") and seg.avg_logprob is not None:
                logprobs.append(float(seg.avg_logprob))
            if hasattr(seg, "no_speech_prob") and seg.no_speech_prob is not None:
                no_speech_probs.append(float(seg.no_speech_prob))
            for w in (seg.words or []):
                words.append(WordTiming(
                    word=w.word.strip(), start=w.start, end=w.end,
                    probability=getattr(w, "probability", 1.0),
                ))
        detected_lang = getattr(info, "language", None) if info is not None else language
        avg_lp = float(sum(logprobs) / len(logprobs)) if logprobs else None
        no_sp = float(max(no_speech_probs)) if no_speech_probs else None
        return BackendResult(
            text="".join(text_parts).strip(),
            words=words,
            language=detected_lang,
            avg_logprob=avg_lp,
            no_speech_prob=no_sp,
        )
