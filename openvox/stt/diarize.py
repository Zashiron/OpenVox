"""Speaker labels for finished utterances (optional; ``[stt] diarize = true``).

Each final utterance is embedded with the speaker encoder that ships with
Chatterbox (MIT licence, a ~6 MB file, already in the model store when
cloning is provisioned, so it works offline and in sovereign mode) and
matched online against the speakers heard so far by cosine similarity:
close enough to a known speaker joins it, otherwise a new speaker starts.

Granularity is one label per utterance (VAD segment), written to the result
and to each of its words. Utterances shorter than ``min_audio_s`` are too
short to identify reliably and get no label. Speakers can also be enrolled
by name (speaker identification) from a few seconds of their voice.
"""
from __future__ import annotations

import os
import threading

import numpy as np

SR = 16000


def _ve_weights_path() -> str:
    from openvox._paths import offline_mode
    from openvox.core.policy import is_sovereign
    from openvox.models.local import CHATTERBOX_ID, installed_path, require_in_store
    stored = installed_path(CHATTERBOX_ID)
    if stored is not None:
        return os.path.join(stored, "ve.safetensors")
    if is_sovereign():
        require_in_store(CHATTERBOX_ID, "the speaker encoder (part of the Chatterbox model)")
    from huggingface_hub import hf_hub_download
    return hf_hub_download("ResembleAI/chatterbox", "ve.safetensors", local_files_only=offline_mode())


class VoiceEncoderEmbedder:
    """256-d unit-length speaker embeddings from 16 kHz mono audio."""

    def __init__(self, device: str = "cpu") -> None:
        import torch
        from chatterbox.models.voice_encoder import VoiceEncoder
        from safetensors.torch import load_file
        self._torch = torch
        self._device = "cuda" if device in ("cuda", "auto") and torch.cuda.is_available() else "cpu"
        ve = VoiceEncoder()
        ve.load_state_dict(load_file(_ve_weights_path()))
        self._ve = ve.to(self._device).eval()
        self._lock = threading.Lock()

    def embed(self, audio_16k: np.ndarray) -> np.ndarray:
        with self._lock, self._torch.inference_mode():
            e = self._ve.embeds_from_wavs([np.asarray(audio_16k, np.float32)], sample_rate=SR,
                                          trim_top_db=None)
        v = np.asarray(e, np.float32).reshape(-1)
        return v / (np.linalg.norm(v) + 1e-9)


class SpeakerTracker:
    """Online speaker clustering with optional named (enrolled) speakers."""

    def __init__(self, embedder, *, threshold: float = 0.75, max_speakers: int = 8,
                 min_audio_s: float = 0.8) -> None:
        self._embedder = embedder
        self.threshold = float(threshold)
        self.max_speakers = int(max_speakers)
        self.min_audio_s = float(min_audio_s)
        self._names: list[str] = []
        self._sums: list[np.ndarray] = []      # running sums of unit embeddings
        self._fixed: list[bool] = []           # enrolled speakers keep their reference
        self._next = 1
        self._lock = threading.Lock()

    @property
    def speakers(self) -> list[str]:
        return list(self._names)

    def enroll(self, name: str, audio_16k: np.ndarray) -> None:
        """Name a speaker from a few seconds of their voice."""
        e = self._embedder.embed(audio_16k)
        with self._lock:
            self._names.append(name)
            self._sums.append(e.copy())
            self._fixed.append(True)

    def assign(self, audio_16k: np.ndarray) -> str | None:
        if len(audio_16k) < self.min_audio_s * SR:
            return None
        e = self._embedder.embed(audio_16k)
        with self._lock:
            if self._sums:
                cents = np.stack([s / (np.linalg.norm(s) + 1e-9) for s in self._sums])
                sims = cents @ e
                best = int(np.argmax(sims))
                full = len(self._names) >= self.max_speakers
                if sims[best] >= self.threshold or full:
                    if not self._fixed[best]:
                        self._sums[best] = self._sums[best] + e
                    return self._names[best]
            name = f"speaker_{self._next}"
            self._next += 1
            self._names.append(name)
            self._sums.append(e.copy())
            self._fixed.append(False)
            return name

    def reset(self) -> None:
        """Forget unnamed speakers (a new conversation); enrolled ones stay."""
        with self._lock:
            keep = [i for i, f in enumerate(self._fixed) if f]
            self._names = [self._names[i] for i in keep]
            self._sums = [self._sums[i] for i in keep]
            self._fixed = [True] * len(keep)
            self._next = 1
