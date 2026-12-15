import contextlib
import io
import logging
import os
import threading

import numpy as np

from openvox.clone.backend import CloneBackend
from openvox.tts.backend import TTSResult

log = logging.getLogger(__name__)

def _quiet_libraries() -> None:
    """Silence noisy third-party warnings/logging so clone output stays clean.

    Chatterbox pulls in torch/diffusers/transformers, which emit FutureWarnings,
    a mel-normalization WARNING, an attention notice, and a stray PerthNet print
    on every run. None are actionable for a caller; suppress them (genuine
    ERROR-level messages still surface).
    """
    import warnings
    # Scoped to the noisy packages only: never silence FutureWarnings for the
    # host application or unrelated libraries.
    warnings.filterwarnings("ignore", category=FutureWarning,
                            module=r"(chatterbox|diffusers|transformers|perth)(\.|$)")
    for name in ("chatterbox", "diffusers", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as _hf_log
        _hf_log.set_verbosity_error()
    except Exception:
        pass
    try:
        from diffusers.utils import logging as _df_log
        _df_log.set_verbosity_error()
    except Exception:
        pass

def _resolve_device(requested: str, cuda_available: bool) -> str:
    if requested in ("cuda", "auto") and cuda_available:
        return "cuda"
    return "cpu"


# One loaded Chatterbox per device, shared by every backend instance in the
# process (cloning, cloned-voice TTS, enrollment). Each model has a lock:
# Chatterbox keeps the active speaker conditioning on the model object
# (``model.conds``), so "set conditioning + generate" must be atomic or
# concurrent requests could speak in each other's voice.
_MODELS: dict[str, tuple[object, threading.RLock]] = {}
_MODELS_LOCK = threading.Lock()


def load_shared_model(requested_device: str):
    """Return ``(model, lock)`` for the Chatterbox model on the resolved device."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    from openvox._paths import apply_offline_env
    apply_offline_env()
    _quiet_libraries()
    import torch
    from chatterbox.tts import ChatterboxTTS

    device = _resolve_device(requested_device, torch.cuda.is_available())
    with _MODELS_LOCK:
        cached = _MODELS.get(device)
        if cached is not None:
            return cached
        if requested_device == "cuda" and device != "cuda":
            log.info("CUDA is not available to torch; loading Chatterbox on CPU "
                     "(slow — install a CUDA torch build for GPU acceleration).")
        # from_pretrained prints a stray "loaded PerthNet ..." line to stdout;
        # swallow it (exceptions still propagate — only stdout is redirected).
        from openvox.core.policy import is_sovereign
        from openvox.models.local import CHATTERBOX_ID, installed_path, require_in_store
        stored = installed_path(CHATTERBOX_ID)          # verified store first
        if stored is None and is_sovereign():
            require_in_store(CHATTERBOX_ID, "the Chatterbox cloning model")
        with contextlib.redirect_stdout(io.StringIO()):
            if stored is not None:
                model = ChatterboxTTS.from_local(stored, device)
            else:
                model = ChatterboxTTS.from_pretrained(device)
        cached = (model, threading.RLock())
        _MODELS[device] = cached
        return cached


class ChatterboxBackend(CloneBackend):
    def __init__(self, device: str = "cuda") -> None:
        self._device = device
        self._model = None
        self._lock = threading.RLock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self._model, self._lock = load_shared_model(self._device)

    def clone(self, text: str, reference_path: str, exaggeration: float,
              cfg: float, *, seed: int | None = None, cancel=None) -> TTSResult:
        if cancel is not None:
            cancel.raise_if_cancelled()
        self._ensure_loaded()
        with self._lock:   # generate(audio_prompt_path=...) rewrites model.conds
            if cancel is not None:
                cancel.raise_if_cancelled()
            if seed is not None:
                import torch
                devices = [torch.cuda.current_device()] if (
                    str(getattr(self._model, "device", "cpu")).startswith("cuda")
                    and torch.cuda.is_available()
                ) else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(int(seed))
                    wav = self._model.generate(
                        text, audio_prompt_path=reference_path,
                        exaggeration=exaggeration, cfg_weight=cfg)
            else:
                wav = self._model.generate(
                    text, audio_prompt_path=reference_path,
                    exaggeration=exaggeration, cfg_weight=cfg)
            sr = int(self._model.sr)
        audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return TTSResult(audio=audio, sample_rate=sr)

    def clone_from_profile(self, text: str, conditionals, exaggeration: float,
                           cfg: float, *, seed: int | None = None, cancel=None) -> TTSResult:
        if cancel is not None:
            cancel.raise_if_cancelled()
        self._ensure_loaded()
        with self._lock:
            if cancel is not None:
                cancel.raise_if_cancelled()
            self._model.conds = conditionals.to(self._model.device)
            if seed is not None:
                import torch
                devices = [torch.cuda.current_device()] if (
                    str(getattr(self._model, "device", "cpu")).startswith("cuda")
                    and torch.cuda.is_available()
                ) else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(int(seed))
                    wav = self._model.generate(text, exaggeration=exaggeration, cfg_weight=cfg)
            else:
                wav = self._model.generate(text, exaggeration=exaggeration, cfg_weight=cfg)
            sr = int(self._model.sr)
        audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return TTSResult(audio=audio, sample_rate=sr)
