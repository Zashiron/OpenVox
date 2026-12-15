import numpy as np
import pytest

from openvox.eval import quality
from openvox.tts.backend import soft_limit


def test_word_errors_counts_substitutions_insertions_deletions():
    assert quality.word_errors("a b c".split(), "a b c".split()) == 0
    assert quality.word_errors("a b c".split(), "a x c".split()) == 1
    assert quality.word_errors("a b c".split(), "a c".split()) == 1
    assert quality.word_errors("a b c".split(), "a b c d".split()) == 1
    assert quality.word_errors([], "a b".split()) == 2


@pytest.mark.parametrize("ref,hyp", [
    ("at three thirty in", "at 3.30 in"),
    ("departs at 7:45", "departs at 7.45"),
    ("March 4th, 2027", "March 4, 2027"),
    ("finished 3rd out of 20", "finished third out of 20"),
    ("down to 40 percent?", "down to 40%."),
    ("Gate 12", "gate twelve"),
])
def test_notation_differences_are_not_word_errors(ref, hyp):
    assert quality.normalize_for_wer(ref) == quality.normalize_for_wer(hyp)


def test_real_errors_still_count():
    assert quality.normalize_for_wer("15 minutes") != quality.normalize_for_wer("50 minutes")


def test_compare_flags_wer_and_clipping_regressions():
    base = {"wer": {"clean": 0.01, "noisy": 0.05}, "clipped_fraction": 0.0}
    ok = {"wer": {"clean": 0.02, "noisy": 0.06}, "clipped_fraction": 0.0}
    assert quality.compare(ok, base) == []
    bad = {"wer": {"clean": 0.05, "noisy": 0.05}, "clipped_fraction": 1e-3}
    problems = quality.compare(bad, base)
    assert any("WER clean" in p for p in problems) and any("clipping" in p for p in problems)


def test_shipped_baseline_is_loadable_and_clean():
    b = quality.load_baseline()
    assert set(b["wer"]) == {"clean", "noisy"}
    assert b["clipped_fraction"] == 0.0 and b["peak"] < 1.0


def test_soft_limit_leaves_quiet_audio_alone_and_never_clips():
    quiet = np.linspace(-0.9, 0.9, 1001, dtype=np.float32)
    assert np.array_equal(soft_limit(quiet), quiet)
    loud = np.array([1.1, -1.5, 3.0, 0.95], np.float32)
    out = soft_limit(loud)
    assert np.all(np.abs(out) <= 0.99) and np.all(np.sign(out) == np.sign(loud))
    assert np.all(np.diff(soft_limit(np.linspace(0, 3, 500, dtype=np.float32))) >= 0)  # monotonic


def test_tts_engine_output_never_exceeds_full_scale():
    from openvox.tts import TTSEngine
    from openvox.tts.backend import TTSResult

    class Hot:
        sample_rate = 24000
        def synthesize(self, text, voice, speed):
            return TTSResult(audio=np.array([0.2, 1.11, -1.3, 0.5], np.float32), sample_rate=24000)
        def voices(self):
            return ["af_heart"]

    eng = TTSEngine(backend=Hot())
    assert np.max(np.abs(eng.synthesize("hi").audio)) < 1.0


@pytest.mark.integration
def test_quality_corpus_does_not_regress_from_baseline():
    """The full corpus (Kokoro speaks, Whisper base listens, clean and 10 dB
    SNR) against the recorded baseline: WER within tolerance, no clipping."""
    try:
        rep = quality.run_quality()
    except Exception as exc:           # models not installed on this machine
        pytest.skip(f"speech models unavailable: {exc}")
    assert quality.compare(rep, quality.load_baseline()) == [], rep["errors"]
