"""Echo-cancellation evaluation on a simulated room (spec sections 7.6, 15.3).

Each scenario plays *far-end* speech through a simulated loudspeaker and room
(bulk delay, exponentially decaying reverberant tail, optional loudspeaker
clipping, an echo-path change, microphone noise) and optionally adds
*near-end* speech (the user talking over playback). Every backend sees the
same microphone signal and reference, and is scored on:

* **ERLE** - echo return loss enhancement on echo-only audio, after a 2 s
  convergence period (higher is better);
* **false barge-ins** - how many times a Silero VAD (or an energy VAD when
  pysilero-vad is missing) plus the agent's 0.3 s debounce would cut
  playback although the user said nothing (must be 0);
* **barge-in detection** - whether, and how fast, the same detector fires
  when the user really speaks over playback;
* **near-end SNR** - how much of the user's speech survives, against the
  residual echo and distortion (higher is better);
* **speed** - processing time relative to real time.

The speech material is the packaged calibration clip, pitch/speed-shifted
to make distinct "talkers". Real-room recordings should complement this
(``openvox duplex check`` records one on the user's own hardware).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from openvox.audio.resample import resample

SR = 16000
FRAME = 512                      # Silero frame at 16 kHz
DEBOUNCE_S = 0.3


@dataclass
class Scenario:
    name: str
    seconds: float = 14.0
    echo_db: float = 0.0          # echo level relative to the far-end signal at the speaker
    delay_ms: float = 60.0        # bulk delay: device latency + acoustic path
    rt60_s: float = 0.25
    clip: float | None = None     # loudspeaker overdrive (tanh drive), None = linear
    near: tuple[float, float] | None = None   # (start_s, duration_s) of user speech
    near_db: float = 0.0          # user speech level relative to the far-end level
    path_change_s: float | None = None
    far: bool = True
    seed: int = 0
    notes: str = ""


SCENARIOS = [
    Scenario("echo_only", notes="laptop speaker, typical room"),
    Scenario("echo_loud_nonlinear", echo_db=6.0, clip=2.5, seed=1,
             notes="loud, distorting speaker close to the mic"),
    Scenario("echo_reverberant", rt60_s=0.6, seed=2, notes="live room, long tail"),
    Scenario("long_delay", delay_ms=260.0, seed=3, notes="Bluetooth-like output latency"),
    Scenario("path_change", path_change_s=7.0, seed=4, notes="speaker/laptop moved mid-way"),
    Scenario("double_talk", near=(7.0, 3.0), seed=5, notes="user barges in at 7 s"),
    Scenario("double_talk_quiet_user", near=(7.0, 3.0), near_db=-10.0, seed=6,
             notes="soft-spoken user, loud playback"),
    Scenario("near_only", far=False, near=(2.0, 4.0), seed=7, notes="no playback: transparency"),
]


def soak_scenarios(minutes: float = 30.0, segment_s: float = 120.0, seed: int = 1000):
    """Randomized echo-only rooms totalling ``minutes`` (the Phase 3 gate:
    zero false barge-ins over 30 minutes of self-talk)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(int(round(minutes * 60 / segment_s))):
        out.append(Scenario(
            f"soak_{i:02d}", seconds=segment_s,
            echo_db=float(rng.uniform(-6, 6)), delay_ms=float(rng.uniform(20, 300)),
            rt60_s=float(rng.uniform(0.15, 0.5)),
            clip=float(rng.uniform(1.5, 3.0)) if rng.random() < 0.3 else None,
            seed=seed + i, notes="randomized room, echo only"))
    return out


# ------------------------------------------------------------------ material



LEVEL = 0.05                     # speech RMS, about -26 dBFS (peaks stay below full scale)


def speech(seconds: float, seed: int, pitch: float = 1.0, level: float = LEVEL) -> np.ndarray:
    """Speech-like material: the calibration clip at ``pitch``, with pauses."""
    from openvox.audio.hal.adapters import decode_file
    from openvox.stt.engine.tune import CALIBRATION_WAV
    import os
    clip, sr = decode_file(os.path.abspath(CALIBRATION_WAV))
    if sr != SR:
        clip = resample(clip, sr, SR)
    voiced = np.flatnonzero(np.abs(clip) > 0.02)
    clip = clip[voiced[0]:voiced[-1]] if len(voiced) else clip
    if pitch != 1.0:
        clip = resample(clip, int(SR * pitch), SR)       # pitch and tempo shift
    clip = clip / (np.sqrt(np.mean(clip ** 2)) + 1e-9) * level
    rng = np.random.default_rng(seed)
    out, n = [], int(seconds * SR)
    total = 0
    while total < n:
        gap = np.zeros(int(rng.uniform(0.15, 0.5) * SR), np.float32)
        piece = clip * rng.uniform(0.7, 1.2)
        out += [piece, gap]
        total += len(piece) + len(gap)
    return np.concatenate(out)[:n].astype(np.float32)


def fftconvolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full linear convolution via FFT (np.convolve is quadratic)."""
    n = len(a) + len(b) - 1
    size = 1 << int(np.ceil(np.log2(max(n, 1))))
    return np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b, size), size)[:n]


def room_ir(delay_ms: float, rt60_s: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = int(delay_ms * SR / 1000)
    tail = int(min(rt60_s, 1.0) * SR)
    t = np.arange(tail) / SR
    decay = np.exp(-6.91 * t / max(rt60_s, 1e-3))         # -60 dB at rt60
    h = np.zeros(d + tail)
    early = rng.standard_normal(tail) * decay * 0.35
    early[0] = 1.0                                          # direct path
    h[d:] = early
    return h / np.sqrt(np.sum(h ** 2))


def render(sc: Scenario) -> dict:
    """Microphone, reference, echo and near-end tracks for a scenario."""
    n = int(sc.seconds * SR)
    rng = np.random.default_rng(sc.seed + 100)
    far = speech(sc.seconds, sc.seed, pitch=1.0) if sc.far else np.zeros(n, np.float32)
    spk = np.tanh(sc.clip * far) / np.tanh(sc.clip) if sc.clip else far
    h1 = room_ir(sc.delay_ms, sc.rt60_s, sc.seed)
    gain = 10 ** (sc.echo_db / 20)
    echo = fftconvolve(spk, h1)[:n] * gain
    if sc.path_change_s is not None:
        h2 = room_ir(sc.delay_ms * 0.8, sc.rt60_s, sc.seed + 50) * 0.8
        k = int(sc.path_change_s * SR)
        echo2 = fftconvolve(spk, h2)[:n] * gain
        echo = np.concatenate([echo[:k], echo2[k:]])
    near = np.zeros(n, np.float32)
    if sc.near is not None:
        s0, dur = sc.near
        talk = speech(dur, sc.seed + 7, pitch=0.8, level=LEVEL * 10 ** (sc.near_db / 20))
        a = int(s0 * SR)
        near[a:a + len(talk)] = talk[:n - a]
    noise = rng.standard_normal(n) * 10 ** (-55 / 20)
    mic = (echo + near + noise).astype(np.float32)
    peak = float(np.max(np.abs(mic)))
    if peak > 0.98:                                     # keep int16 backends unclipped
        k = 0.98 / peak
        mic, echo, near, far = mic * k, echo * k, near * k, far * k
    return {"mic": mic, "ref": far.astype(np.float32), "echo": echo.astype(np.float32),
            "near": near}


# ------------------------------------------------------------------ scoring

class _Detector:
    """VAD + the agent's continuous-speech debounce."""

    def __init__(self) -> None:
        try:
            from openvox.stt.audio.vad import SileroVAD
            self.vad = SileroVAD(threshold=0.5, sample_rate=SR)
            self.kind = "silero"
        except Exception:
            self.vad = None
            self.kind = "energy"

    def triggers(self, audio: np.ndarray) -> list[float]:
        """Times (s) at which a barge-in would fire."""
        if self.vad is not None:
            self.vad.reset()
        need = int(round(DEBOUNCE_S * SR / FRAME))
        run, out, armed = 0, [], True
        for i in range(0, len(audio) - FRAME + 1, FRAME):
            f = audio[i:i + FRAME]
            speech_ = (self.vad.is_speech(f) if self.vad is not None
                       else float(np.sqrt(np.mean(f ** 2))) > 0.02)
            run = run + 1 if speech_ else 0
            if run >= need and armed:
                out.append((i + FRAME) / SR)
                armed = False
            if run == 0:
                armed = True
        return out


def _mag(x: np.ndarray, n: int = 512) -> np.ndarray:
    hop = n // 2
    w = np.hanning(n)
    frames = [x[i:i + n] * w for i in range(0, len(x) - n + 1, hop)]
    spec = np.abs(np.fft.rfft(np.array(frames), axis=1))
    f = np.fft.rfftfreq(n, 1 / SR)
    return spec[:, (f >= 100) & (f <= 7000)]


def _db(a: float, b: float) -> float:
    return float(10 * np.log10((a + 1e-12) / (b + 1e-12)))


def score(sc: Scenario, tracks: dict, out: np.ndarray, latency: int, det: _Detector) -> dict:
    n = len(tracks["mic"])
    y = np.zeros(n, np.float32)
    y[:n - latency] = out[latency:]                       # align output with input
    echo, near = tracks["echo"], tracks["near"]
    res: dict = {}
    conv = int(2.0 * SR)
    echo_only = np.zeros(n, bool)
    echo_only[conv:] = True
    echo_only &= np.abs(near) < 1e-6
    if sc.far:
        act = echo_only & (np.abs(echo) > 1e-4)
        res["erle_db"] = round(_db(np.mean(tracks["mic"][act] ** 2), np.mean(y[act] ** 2)), 1)
    trig = det.triggers(y)
    if sc.near is None:
        res["false_barge_ins"] = len(trig)
    else:
        s0, dur = sc.near
        false = [t for t in trig if t < s0 or t > s0 + dur + 0.5]
        hits = [t for t in trig if s0 <= t <= s0 + dur + 0.5]
        res["false_barge_ins"] = len(false)
        res["barge_in_detected"] = bool(hits)
        res["detection_ms"] = round(1000 * (hits[0] - s0)) if hits else None
        a, b = int(s0 * SR), int((s0 + dur) * SR)
        # Phase-insensitive: compare short-time magnitude spectra (100 Hz-7 kHz),
        # so harmless phase shifts (e.g. WebRTC's 80 Hz high-pass filter) are not
        # scored as damage, but suppression and residual echo are.
        S, Y = _mag(near[a:b]), _mag(y[a:b])
        res["near_snr_db"] = round(_db(np.sum(S ** 2), np.sum((Y - S) ** 2)), 1)
        res["near_level_db"] = round(_db(np.sum(Y ** 2), np.sum(S ** 2)), 1)
    return res


def evaluate(backends=("none", "numpy", "webrtc", "hybrid"), scenarios=SCENARIOS,
             warmup_s: float = 2.0) -> dict:
    from openvox.audio.duplex.aec import create_echo_canceller, webrtc_available
    det = _Detector()
    rendered: dict = {}                   # each room is rendered once, shared by backends
    report = {"detector": det.kind, "debounce_s": DEBOUNCE_S, "warmup_s": warmup_s,
              "scenario_names": [s.name for s in scenarios], "backends": {}}
    for backend in backends:
        if backend in ("dtln", "hybrid-dtln"):
            from openvox.audio.duplex.dtln import dtln_available
            if not dtln_available():
                report_skip = "ai-edge-litert or the DTLN-aec models (<cache>/aec/dtln) missing"
                report["backends"][backend] = {"status": "skipped", "reason": report_skip}
                continue
        if backend in ("webrtc", "hybrid") and not webrtc_available():
            report["backends"][backend] = {"status": "skipped",
                                           "reason": "livekit (WebRTC APM) not installed"}
            continue
        rows = {}
        proc_s = audio_s = 0.0
        for sc in scenarios:
            tracks = rendered.get(sc.name)
            if tracks is None:
                tracks = rendered[sc.name] = render(sc)
            aec = create_echo_canceller(backend, SR,
                                        warmup_s=warmup_s if backend != "none" else 0.0)
            t0 = time.perf_counter()
            out = np.concatenate([aec.process(tracks["mic"][i:i + FRAME], tracks["ref"][i:i + FRAME])
                                  for i in range(0, len(tracks["mic"]), FRAME)])
            proc_s += time.perf_counter() - t0
            audio_s += sc.seconds
            rows[sc.name] = score(sc, tracks, out, getattr(aec, "latency", 0), det)
        report["backends"][backend] = {"status": "ok", "x_realtime": round(audio_s / proc_s, 1),
                                       "scenarios": rows}
    return report


def format_table(report: dict) -> str:
    names = report.get("scenario_names") or [s.name for s in SCENARIOS]
    lines = [f"detector: {report['detector']} + {report['debounce_s']} s debounce; "
             f"warm-up guard {report.get('warmup_s', 0)} s", ""]
    for backend, r in report["backends"].items():
        if r["status"] != "ok":
            lines.append(f"{backend}: {r['status']} ({r.get('reason', '')})")
            continue
        lines.append(f"{backend}  ({r['x_realtime']}x real time)")
        lines.append(f"  {'scenario':<24}{'ERLE dB':>8}{'false':>7}{'detect':>8}{'det ms':>8}"
                     f"{'near SNR':>10}{'near lvl':>10}")
        for name in names:
            s = r["scenarios"].get(name, {})
            lines.append(f"  {name:<24}{str(s.get('erle_db', '-')):>8}"
                         f"{str(s.get('false_barge_ins', '-')):>7}"
                         f"{str(s.get('barge_in_detected', '-')):>8}"
                         f"{str(s.get('detection_ms', '-')):>8}"
                         f"{str(s.get('near_snr_db', '-')):>10}"
                         f"{str(s.get('near_level_db', '-')):>10}")
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ real hardware

def record_room(seconds: float = 12.0, *, input_device=None, output_device=None,
                level: float = 0.3) -> dict:
    """Play speech through the real speakers while recording the microphone
    (``sounddevice.playrec`` keeps both sample-aligned). Stay quiet while it
    runs: everything the microphone hears should be echo."""
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError('recording needs sounddevice: pip install "openvox[stt]"') from exc
    far = speech(seconds, 11, level=level)
    far[: SR // 2] = 0.0                                  # half a second of room noise first
    rec = sd.playrec(far, samplerate=SR, channels=1, dtype="float32",
                     device=(input_device, output_device))
    sd.wait()
    mic = np.asarray(rec, np.float32).reshape(-1)[:len(far)]
    return {"mic": mic, "ref": far.astype(np.float32), "seconds": seconds}


def evaluate_recording(rec: dict, backends=("none", "numpy", "webrtc", "hybrid")) -> dict:
    """ERLE and false barge-ins of each backend on a real echo-only recording."""
    from openvox.audio.duplex.aec import create_echo_canceller, webrtc_available
    det = _Detector()
    mic, ref = rec["mic"], rec["ref"]
    noise = float(np.mean(mic[: SR // 2] ** 2)) if len(mic) > SR else 0.0
    echo_db = _db(float(np.mean(mic[SR:] ** 2)), noise) if noise > 0 else None
    out = {"detector": det.kind, "echo_over_noise_db": round(echo_db, 1) if echo_db else None,
           "backends": {}}
    for b in backends:
        if b in ("dtln", "hybrid-dtln"):
            from openvox.audio.duplex.dtln import dtln_available
            if not dtln_available():
                report_skip = "ai-edge-litert or the DTLN-aec models (<cache>/aec/dtln) missing"
                out["backends"][b] = {"status": "skipped", "reason": report_skip}
                continue
        if b in ("webrtc", "hybrid") and not webrtc_available():
            out["backends"][b] = {"status": "skipped", "reason": "livekit not installed"}
            continue
        aec = create_echo_canceller(b, SR, warmup_s=0.0)
        y = np.concatenate([aec.process(mic[i:i + FRAME], ref[i:i + FRAME])
                            for i in range(0, len(mic), FRAME)])
        lat = getattr(aec, "latency", 0)
        y = np.concatenate([y[lat:], np.zeros(lat, np.float32)])
        tail = slice(int(min(4.0, len(mic) / SR / 2) * SR), None)
        trig = det.triggers(y)
        out["backends"][b] = {
            "status": "ok",
            "erle_db": round(_db(float(np.mean(mic[tail] ** 2)), float(np.mean(y[tail] ** 2))), 1),
            "false_barge_ins": len(trig),
            "false_after_warmup": len([t for t in trig if t > 2.5]),
        }
    return out
