from dataclasses import dataclass, field
import logging
import os

import numpy as np

log = logging.getLogger(__name__)

VE_SR = 16000
GEN_SR = 24000


@dataclass(frozen=True)
class ClipVerdict:
    path: str
    accepted: bool
    duration_s: float
    rms: float
    clipping_ratio: float
    speech_ratio: float
    snr_db: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return {
            "path": os.path.basename(self.path) if self.path else "",
            "accepted": self.accepted,
            "duration_s": round(self.duration_s, 3),
            "rms": round(self.rms, 5),
            "clipping_ratio": round(self.clipping_ratio, 5),
            "speech_ratio": round(self.speech_ratio, 3),
            "snr_db": round(self.snr_db, 2),
            "reasons": list(self.reasons),
        }


def rms(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a ** 2)))


def clipping_ratio(a: np.ndarray, threshold: float = 0.999) -> float:
    arr = np.asarray(a, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.mean(np.abs(arr) >= threshold))


def estimate_snr_db(a: np.ndarray, sr: int) -> float:
    """Estimate speech-to-noise ratio (dB) from short-frame RMS percentiles."""
    arr = np.asarray(a, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sr <= 0:
        return 0.0
    frame_len = max(1, int(0.02 * sr))
    n_frames = len(arr) // frame_len
    if n_frames < 2:
        r = rms(arr)
        return 30.0 if r > 1e-4 else 0.0
    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    noise = float(np.percentile(frame_rms, 15))
    signal = float(np.percentile(frame_rms, 90))
    if signal <= 1e-7:
        return 0.0
    if noise <= 1e-7:
        return 60.0
    return float(max(-20.0, min(60.0, 20.0 * np.log10(signal / noise))))


def speech_activity_ratio(a: np.ndarray, sr: int, *,
                          vad=None, energy_threshold: float = 0.015) -> float:
    arr = np.asarray(a, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sr <= 0:
        return 0.0
    frame_len = max(1, int(0.032 * sr))
    n_frames = len(arr) // frame_len
    if n_frames == 0:
        return 1.0 if rms(arr) >= energy_threshold else 0.0
    active = 0
    if vad is not None:
        vad.reset()
        for i in range(n_frames):
            f = arr[i * frame_len:(i + 1) * frame_len]
            if vad.is_speech(f):
                active += 1
        vad.reset()
    else:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active = int(np.sum(frame_rms >= energy_threshold))
    return float(active / n_frames)


def assess_clip_quality(
    a: np.ndarray,
    sr: int,
    *,
    path: str = "",
    min_rms: float = 0.01,
    min_dur_s: float = 1.0,
    min_speech_ratio: float = 0.0,
    max_clip_ratio: float = 0.1,
    min_snr_db: float | None = None,
    vad=None,
) -> ClipVerdict:
    arr = np.asarray(a, dtype=np.float32).reshape(-1)
    dur = float(len(arr) / sr) if sr else 0.0
    level = rms(arr)
    clip = clipping_ratio(arr)
    speech_r = speech_activity_ratio(arr, sr, vad=vad, energy_threshold=max(min_rms, 0.005))
    snr = estimate_snr_db(arr, sr)
    reasons: list[str] = []
    if dur < min_dur_s:
        reasons.append(f"duration {dur:.2f}s < {min_dur_s:.2f}s")
    if level < min_rms:
        reasons.append(f"rms {level:.4f} < {min_rms:.4f}")
    if clip > max_clip_ratio:
        reasons.append(f"clipping {clip:.2%} > {max_clip_ratio:.2%}")
    if speech_r < min_speech_ratio:
        reasons.append(f"speech_ratio {speech_r:.2f} < {min_speech_ratio:.2f}")
    if min_snr_db is not None and snr < min_snr_db:
        reasons.append(f"snr {snr:.1f} dB < {min_snr_db:.1f} dB")
    return ClipVerdict(
        path=path,
        accepted=not reasons,
        duration_s=dur,
        rms=level,
        clipping_ratio=clip,
        speech_ratio=speech_r,
        snr_db=snr,
        reasons=tuple(reasons),
    )


def passes_gate(a: np.ndarray, sr: int, min_rms: float, min_dur_s: float) -> bool:
    return len(a) >= min_dur_s * sr and rms(a) >= min_rms


def segment(a: np.ndarray, sr: int, max_clip_s: float, min_rms: float):
    a = np.asarray(a, dtype=np.float32)
    win = int(max_clip_s * sr)
    if len(a) <= win:
        return [a]
    out = []
    for start in range(0, len(a), win):
        chunk = a[start:start + win]
        if rms(chunk) >= min_rms:
            out.append(chunk)
    return out


def _resample(a: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return np.asarray(a, dtype=np.float32)
    from openvox.audio.resample import resample
    return resample(np.asarray(a, dtype=np.float32), orig_sr, target_sr)


def prepare_with_report(
    paths, *, enhance, device, min_rms, min_dur_s, max_clip_s,
    min_speech_ratio: float = 0.0, max_clip_ratio: float = 0.1,
    min_snr_db: float | None = None,
):
    from openvox.audio.hal.adapters import decode_file
    clips_16k, clips_24k = [], []
    verdicts: list[ClipVerdict] = []
    enhancer = None
    for path in paths:
        audio, sr = decode_file(os.fspath(path))
        if enhance:
            try:
                if enhancer is None:
                    from openvox.enhance import EnhanceEngine
                    enhancer = EnhanceEngine(device=device)
                res = enhancer.enhance(audio, sr)
                audio, sr = res.audio, res.sample_rate
            except Exception as exc:  # graceful: use the raw clip
                log.info("Clip enhancement unavailable (%s); using the raw clip.", exc)
        for seg in segment(audio, sr, max_clip_s, min_rms):
            verdict = assess_clip_quality(
                seg, sr, path=os.fspath(path), min_rms=min_rms, min_dur_s=min_dur_s,
                min_speech_ratio=min_speech_ratio, max_clip_ratio=max_clip_ratio,
                min_snr_db=min_snr_db,
            )
            verdicts.append(verdict)
            if not verdict.accepted:
                continue
            clips_16k.append(_resample(seg, sr, VE_SR))
            clips_24k.append(_resample(seg, sr, GEN_SR))
    return clips_16k, clips_24k, verdicts


def prepare(paths, *, enhance, device, min_rms, min_dur_s, max_clip_s):
    clips_16k, clips_24k, _ = prepare_with_report(
        paths, enhance=enhance, device=device,
        min_rms=min_rms, min_dur_s=min_dur_s, max_clip_s=max_clip_s,
    )
    return clips_16k, clips_24k
