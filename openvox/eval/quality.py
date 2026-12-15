"""Speech quality corpus: word error rate and clipping, offline and repeatable.

The corpus is synthesized: each sentence (numbers, dates, units, names and
plain prose, chosen to exercise text normalization) is spoken by Kokoro in
several voices, the audio is checked for clipping, and Whisper transcribes it
back, clean and with added noise. Reference and transcript are compared after
the same normalization (numbers to words, punctuation and case removed).

``openvox quality`` prints the report; ``--save-baseline`` records it; and
``--check`` fails when WER or clipping regress past the recorded baseline.
The round trip measures the whole speech stack: a WER rise means either
synthesis got less intelligible or recognition got worse, and the per-voice
and per-condition rows say which.
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np

CORPUS = (
    "The meeting moved to Tuesday at three thirty in the afternoon.",
    "Please set a timer for 15 minutes.",
    "It is 72 degrees outside with a light breeze from the west.",
    "My flight leaves on March 4th, 2027 from gate 12.",
    "Add two cups of flour and 1.5 teaspoons of salt.",
    "The package weighs 3 kilograms and costs $24.99.",
    "Doctor Patel will see you in room 204.",
    "Turn left at the second traffic light, then drive 300 meters.",
    "We sold 1,250 tickets in the first hour.",
    "Remind me to call Sarah about the quarterly report.",
    "The quick brown fox jumps over the lazy dog.",
    "Can you turn the kitchen lights down to 40 percent?",
    "The train to Boston departs at 7:45 tomorrow morning.",
    "She was born in 1987 and moved to Chicago when she was 12.",
    "Our team finished 3rd out of 20 in the regional finals.",
    "Battery is at 18 percent, so please plug in the charger.",
)
VOICES = ("af_heart", "am_michael", "bf_emma")
NOISE_SNR_DB = 10.0
CLIP_LEVEL = 0.999
# a regression is a WER rise above the baseline by more than this (absolute)
WER_TOLERANCE = 0.02


def normalize_for_wer(text: str) -> list[str]:
    from openvox.tts.normalize import normalize_text
    # Whisper writes times as 3.30 / 7.45 and drops ordinal suffixes; score
    # the words, not the notation
    text = re.sub(r"\b(\d{1,2})[.:](\d{2})\b", r"\1 \2", text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", r"\1", text)
    t = normalize_text(text.replace("%", " percent"), "en").lower()
    t = t.replace("-", " ")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return [_cardinal(w) for w in t.split()]


_ORDINALS = {"first": "one", "second": "two", "third": "three", "fifth": "five",
             "eighth": "eight", "ninth": "nine", "twelfth": "twelve"}
_TH_STEMS = {"four", "six", "seven", "ten", "eleven", "hundred", "thousand", "million"}


def _cardinal(w: str) -> str:
    """Score an ordinal as its number ('3rd', 'third' and '3' all match)."""
    if w in _ORDINALS:
        return _ORDINALS[w]
    if w.endswith("ieth"):
        return w[:-4] + "y"
    if w.endswith("th") and (w[:-2] in _TH_STEMS or w[:-2].endswith("teen")):
        return w[:-2]
    return w


def word_errors(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over words (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def _resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    from openvox.audio.resample import resample
    return resample(audio, sr, target)


def _add_noise(audio: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = float(np.mean(audio ** 2)) or 1e-12
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    noise *= np.sqrt(p / 10 ** (snr_db / 10))
    return (audio + noise).astype(np.float32)


def run_quality(*, stt_model: str = "base", device: str = "cpu", compute_type: str = "int8",
                voices=VOICES, corpus=CORPUS, tts=None, stt_backend=None) -> dict:
    from openvox.stt.engine.backend import invoke_transcribe
    if tts is None:
        from openvox.tts import TTSEngine
        tts = TTSEngine(device=device)
    if stt_backend is None:
        from openvox.stt.engine.faster_whisper_backend import FasterWhisperBackend
        stt_backend = FasterWhisperBackend(model=stt_model, device=device,
                                           compute_type=compute_type, autotune="off")
    t0 = time.perf_counter()
    rows = []
    errs = {"clean": [0, 0], "noisy": [0, 0]}
    per_voice: dict[str, list[int]] = {}
    clipped = total = 0
    peak = 0.0
    for v_i, voice in enumerate(voices):
        for s_i, sentence in enumerate(corpus):
            res = tts.synthesize(sentence, voice=voice)
            a = np.asarray(res.audio, np.float32)
            clipped += int(np.sum(np.abs(a) >= CLIP_LEVEL))
            total += len(a)
            peak = max(peak, float(np.max(np.abs(a))) if len(a) else 0.0)
            a16 = _resample(a, res.sample_rate, 16000)
            ref = normalize_for_wer(sentence)
            for cond, audio in (("clean", a16),
                                ("noisy", _add_noise(a16, NOISE_SNR_DB, 1000 * v_i + s_i))):
                hyp_text = invoke_transcribe(stt_backend, audio, 16000, "en", False).text
                e = word_errors(ref, normalize_for_wer(hyp_text))
                errs[cond][0] += e
                errs[cond][1] += len(ref)
                pv = per_voice.setdefault(f"{voice}/{cond}", [0, 0])
                pv[0] += e
                pv[1] += len(ref)
                if e:
                    rows.append({"voice": voice, "condition": cond, "ref": sentence,
                                 "hyp": hyp_text.strip(), "errors": e})
    return {
        "stt_model": stt_model, "device": device, "compute_type": compute_type,
        "voices": list(voices), "sentences": len(corpus), "noise_snr_db": NOISE_SNR_DB,
        "wer": {c: round(e / max(1, n), 4) for c, (e, n) in errs.items()},
        "wer_by_voice": {k: round(e / max(1, n), 4) for k, (e, n) in per_voice.items()},
        "clipped_fraction": clipped / max(1, total),
        "peak": round(peak, 4),
        "errors": rows,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def compare(report: dict, baseline: dict) -> list[str]:
    """Regressions of ``report`` against ``baseline`` (empty list = pass)."""
    problems = []
    for cond, base in baseline["wer"].items():
        now = report["wer"].get(cond)
        if now is not None and now > base + WER_TOLERANCE:
            problems.append(f"WER {cond}: {now:.3f} > baseline {base:.3f} + {WER_TOLERANCE}")
    if report["clipped_fraction"] > baseline["clipped_fraction"] + 1e-5:
        problems.append(f"clipping: {report['clipped_fraction']:.2e} of samples > baseline "
                        f"{baseline['clipped_fraction']:.2e}")
    return problems


def default_baseline_path() -> str:
    return os.path.join(os.path.dirname(__file__), "quality_baseline.json")


def save_baseline(report: dict, path: str | None = None) -> str:
    path = path or default_baseline_path()
    keep = {k: report[k] for k in ("stt_model", "device", "compute_type", "voices", "sentences",
                                   "noise_snr_db", "wer", "wer_by_voice", "clipped_fraction", "peak")}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(keep, fh, indent=2)
        fh.write("\n")
    return path


def load_baseline(path: str | None = None) -> dict:
    with open(path or default_baseline_path(), encoding="utf-8") as fh:
        return json.load(fh)
