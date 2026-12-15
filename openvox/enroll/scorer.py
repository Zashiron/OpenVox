from dataclasses import dataclass
import re

import numpy as np

from openvox.enroll.aggregate import l2_normalize, cosine

_PUNCT = re.compile(r"[^\w\s]+")


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute normalized word error rate (WER) between reference and hypothesis."""
    ref_w = _PUNCT.sub(" ", reference.lower()).split()
    hyp_w = _PUNCT.sub(" ", hypothesis.lower()).split()
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    dp = list(range(len(hyp_w) + 1))
    for i, rw in enumerate(ref_w, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp_w, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[-1] / len(ref_w))


@dataclass(frozen=True)
class ScoreBreakdown:
    score: float
    speaker_similarity: float
    penalty: float
    intelligibility_wer: float | None = None


def score_embedding_detailed(
    backend, emb, reference, target_centroid, probes,
    realizability_lambda, clip_embs, exaggeration, seed,
    *, transcribe_fn=None,
) -> ScoreBreakdown:
    conds = backend.make_conditionals(emb, reference, exaggeration)
    sims = []
    wers = []
    for text in probes:
        wav, sr = backend.generate(conds, text, seed)
        out = backend.ve_embed(wav, sr)
        sims.append(cosine(out, target_centroid))
        if transcribe_fn is not None:
            hyp = transcribe_fn(wav, sr)
            wers.append(word_error_rate(text, hyp))
    similarity = float(np.mean(sims))
    unit_emb = l2_normalize(np.asarray(emb, dtype=np.float32))
    unit_clips = l2_normalize(np.asarray(clip_embs, dtype=np.float32), axis=1)
    penalty = float(np.min(np.linalg.norm(unit_clips - unit_emb, axis=1)))
    total = similarity - realizability_lambda * penalty
    mean_wer = float(np.mean(wers)) if wers else None
    return ScoreBreakdown(
        score=total,
        speaker_similarity=similarity,
        penalty=penalty,
        intelligibility_wer=mean_wer,
    )


def score_embedding(backend, emb, reference, target_centroid, probes,
                    realizability_lambda, clip_embs, exaggeration, seed) -> float:
    return score_embedding_detailed(
        backend, emb, reference, target_centroid, probes,
        realizability_lambda, clip_embs, exaggeration, seed,
    ).score
