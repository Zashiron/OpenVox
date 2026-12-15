import pathlib
import sys
import numpy as np
import pytest

from openvox.clone.evaluate import evaluate_cloning
from openvox.enhance.config import EnhanceConfig
from openvox.enhance.engine import EnhanceEngine
from openvox.enhance.resemble_backend import ResembleEnhanceBackend
from openvox.enroll.config import EnrollConfig
from openvox.enroll.engine import VoiceEnrollEngine
from openvox.enroll.prep import assess_clip_quality
from openvox.enroll.scorer import word_error_rate
from openvox.tts.backend import TTSResult


def test_clip_quality_assessment_detects_clipping_and_silence():
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), dtype=np.float32)
    clean = 0.2 * np.sin(2 * np.pi * 220 * t)
    v_ok = assess_clip_quality(clean, sr, path="clean.wav", min_speech_ratio=0.3)
    assert v_ok.accepted is True
    assert v_ok.clipping_ratio == 0.0

    clipped = np.clip(5.0 * np.sin(2 * np.pi * 220 * t), -1.0, 1.0)
    v_bad = assess_clip_quality(clipped, sr, path="clipped.wav", max_clip_ratio=0.05)
    assert v_bad.accepted is False
    assert any("clipping" in r for r in v_bad.reasons)


def test_word_error_rate_and_clone_evaluation():
    assert word_error_rate("hello world", "Hello, world!") == 0.0
    assert word_error_rate("one two", "one three") == pytest.approx(0.5)

    sr = 16000
    tone = 0.2 * np.sin(np.linspace(0, 100, sr, dtype=np.float32))
    report = evaluate_cloning(
        generate_fn=lambda p: (tone, sr),
        embed_fn=lambda w, s: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        reference_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        prompts=["Hello world.", "Testing one two."],
        transcribe_fn=lambda w, s: "hello world" if w is tone else "",
    )
    assert report.speaker_similarity_mean == pytest.approx(1.0)
    assert report.consistency_mean == pytest.approx(1.0)
    assert report.intelligibility_wer_mean is not None
    assert len(report.prompts) == 2


def test_cpu_stage_b_runs_with_time_budget(monkeypatch):
    class _DiffClipBackend:
        cuda_available = False
        model_sr = 24000

        def embed_clips(self, wavs_16k):
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        def reference_from_clip(self, c16, c24):
            return {"gen": "r", "cond_prompt": None}

        def make_conditionals(self, emb, ref, exag):
            return np.asarray(emb, dtype=np.float32)

        def generate(self, conds, text, seed):
            return conds, 16000

        def ve_embed(self, wav, sr):
            # Prefers the first clip direction strongly
            target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            val = float(np.dot(wav, target))
            return np.array([val, 1.0 - abs(val), 0.0], dtype=np.float32)

    monkeypatch.setattr(
        "openvox.enroll.engine.prepare_with_report",
        lambda *a, **k: ([np.ones(16000, np.float32)] * 2, [np.ones(24000, np.float32)] * 2, []),
    )
    eng = VoiceEnrollEngine(
        device="cpu",
        config=EnrollConfig(device="cpu", enhance_clips=False, cpu_max_evals=6, max_seconds=5.0),
        backend=_DiffClipBackend(),
    )
    prof = eng.enroll(["a.wav", "b.wav"])
    assert "enrollment_report" in prof.metadata
    assert prof.metadata["enrollment_report"]["device"] == "cpu"


def test_enhance_only_if_better_and_host_isolation():
    # Host process must remain clean (no deepspeed mock or PosixPath patch)
    before_ds = sys.modules.get("deepspeed")
    before_posix = pathlib.PosixPath

    class _NoisyBackend:
        def enhance(self, audio, sr):
            # Return flat noise (worse SNR than clean speech bursts)
            rng = np.random.default_rng(0)
            return TTSResult(audio=rng.normal(0, 0.2, len(audio)).astype(np.float32), sample_rate=sr)

    sr = 16000
    clean = np.zeros(sr, dtype=np.float32)
    clean[sr // 4: sr // 2] = 0.5 * np.sin(np.linspace(0, 200, sr // 4, dtype=np.float32))
    eng = EnhanceEngine(config=EnhanceConfig(device="cpu", only_if_better=True), backend=_NoisyBackend())
    out = eng.enhance(clean, sr)
    np.testing.assert_array_equal(out.audio, clean)

    # Instantiating ResembleEnhanceBackend with isolated=True does not pollute host
    rb = ResembleEnhanceBackend(EnhanceConfig(device="cpu", isolated=True))
    rb.close()
    assert sys.modules.get("deepspeed") is before_ds
    assert pathlib.PosixPath is before_posix
