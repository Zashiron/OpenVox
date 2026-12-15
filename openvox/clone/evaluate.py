"""Multi-metric voice cloning evaluation (similarity, consistency, intelligibility, audio quality)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from openvox.enroll.aggregate import cosine
from openvox.enroll.prep import estimate_snr_db, clipping_ratio
from openvox.enroll.scorer import word_error_rate


@dataclass(frozen=True)
class PromptEval:
    prompt: str
    speaker_similarity: float
    wer: float | None
    snr_db: float
    clipping_ratio: float
    rms_dbfs: float
    duration_s: float


@dataclass(frozen=True)
class CloneEvaluationReport:
    speaker_similarity_mean: float
    speaker_similarity_std: float
    consistency_mean: float
    intelligibility_wer_mean: float | None
    snr_db_mean: float
    max_clipping_ratio: float
    loudness_dbfs_mean: float
    prompts: list[PromptEval] = field(default_factory=list)


def evaluate_cloning(
    generate_fn: Callable[[str], tuple[np.ndarray, int]],
    embed_fn: Callable[[np.ndarray, int], np.ndarray],
    reference_embedding: np.ndarray,
    prompts: list[str],
    *,
    transcribe_fn: Callable[[np.ndarray, int], str] | None = None,
) -> CloneEvaluationReport:
    """Evaluate cloned outputs across prompts without collapsing everything to one score."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    ref_emb = np.asarray(reference_embedding, dtype=np.float32).reshape(-1)
    out_embs: list[np.ndarray] = []
    rows: list[PromptEval] = []

    for prompt in prompts:
        wav, sr = generate_fn(prompt)
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        emb = np.asarray(embed_fn(arr, sr), dtype=np.float32).reshape(-1)
        out_embs.append(emb)
        sim = float(cosine(emb, ref_emb))
        wer = None
        if transcribe_fn is not None:
            hyp = transcribe_fn(arr, sr)
            wer = float(word_error_rate(prompt, hyp))
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
        rows.append(PromptEval(
            prompt=prompt,
            speaker_similarity=sim,
            wer=wer,
            snr_db=float(estimate_snr_db(arr, sr)),
            clipping_ratio=float(clipping_ratio(arr)),
            rms_dbfs=dbfs,
            duration_s=float(len(arr) / sr) if sr else 0.0,
        ))

    sims = [r.speaker_similarity for r in rows]
    pair_sims: list[float] = []
    for i in range(len(out_embs)):
        for j in range(i + 1, len(out_embs)):
            pair_sims.append(float(cosine(out_embs[i], out_embs[j])))
    wers = [r.wer for r in rows if r.wer is not None]

    return CloneEvaluationReport(
        speaker_similarity_mean=float(np.mean(sims)),
        speaker_similarity_std=float(np.std(sims)),
        consistency_mean=float(np.mean(pair_sims)) if pair_sims else 1.0,
        intelligibility_wer_mean=float(np.mean(wers)) if wers else None,
        snr_db_mean=float(np.mean([r.snr_db for r in rows])),
        max_clipping_ratio=float(max(r.clipping_ratio for r in rows)),
        loudness_dbfs_mean=float(np.mean([r.rms_dbfs for r in rows])),
        prompts=rows,
    )
