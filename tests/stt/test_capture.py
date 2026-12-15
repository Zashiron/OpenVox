"""Regression tests for STT capture defects found in the audit."""
import queue
import subprocess
import sys

import numpy as np
import pytest

from openvox.stt.audio.sources import MicSource
from openvox.stt.config import Config
from openvox.stt.engine.backend import StreamingBackend, BackendResult
from openvox.stt.engine.local_agreement import LocalAgreement
from openvox.stt.engine.transcriber import StreamingTranscriber
from openvox.stt.events import FinalResult, PartialResult, WordTiming

FRAME = 512  # 32 ms @ 16 kHz


class ListSource:
    def __init__(self, frames): self._frames = frames
    def frames(self): return iter(self._frames)
    def close(self): pass


class PatternVAD:
    def __init__(self, pattern): self._p = list(pattern); self._i = 0; self.resets = 0
    def is_speech(self, frame):
        v = self._p[self._i] if self._i < len(self._p) else False
        self._i += 1
        return v
    def reset(self): self.resets += 1


class RecordingBackend(StreamingBackend):
    """Records the final audio; one word at t=0..0.1 s of the utterance."""
    def __init__(self): self.final_audio = None
    def transcribe(self, audio, sample_rate, language, word_timestamps):
        if word_timestamps:
            self.final_audio = audio.copy()
            return BackendResult(text="hi", words=[WordTiming("hi", 0.0, 0.1, 1.0)])
        return BackendResult(text="hi")


def _frames(pattern):
    """Frame i is filled with the value i+1, so we can tell which survived."""
    return [np.full(FRAME, float(i + 1), dtype=np.float32) for i in range(len(pattern))]


def _cfg(**kw):
    base = dict(window_interval_ms=10_000, min_silence_ms=128, min_speech_ms=32,
                sample_rate=16000, device="cpu", compute_type="int8")
    base.update(kw)
    return Config(**base)


def _kept_frame_ids(audio):
    return sorted({int(v) for v in audio[::FRAME]})


def test_pre_roll_keeps_audio_before_vad_onset():
    pattern = [False] * 6 + [True] * 3 + [False] * 4
    rec = RecordingBackend()
    t = StreamingTranscriber(rec, PatternVAD(pattern), _cfg(pre_roll_ms=64, post_roll_ms=0))
    list(t.run(ListSource(_frames(pattern))))
    # frames 5,6 (64 ms before onset at frame 7) + speech frames 7..9
    assert _kept_frame_ids(rec.final_audio) == [5, 6, 7, 8, 9]


def test_post_roll_keeps_trailing_audio():
    pattern = [True] * 3 + [False] * 4
    rec = RecordingBackend()
    t = StreamingTranscriber(rec, PatternVAD(pattern), _cfg(pre_roll_ms=0, post_roll_ms=64))
    list(t.run(ListSource(_frames(pattern))))
    assert _kept_frame_ids(rec.final_audio) == [1, 2, 3, 4, 5]   # 2 trailing frames kept


def test_pauses_inside_an_utterance_are_kept():
    pattern = [True, True, False, True, True] + [False] * 4      # short pause at frame 3
    rec = RecordingBackend()
    t = StreamingTranscriber(rec, PatternVAD(pattern), _cfg(pre_roll_ms=0, post_roll_ms=0))
    list(t.run(ListSource(_frames(pattern))))
    assert _kept_frame_ids(rec.final_audio) == [1, 2, 3, 4, 5]


def test_far_earlier_blip_is_not_pulled_into_next_utterance():
    # blip, then a long silence (> pre-roll), then real speech
    pattern = [True] + [False] * 12 + [True] * 3 + [False] * 4
    rec = RecordingBackend()
    t = StreamingTranscriber(rec, PatternVAD(pattern),
                             _cfg(min_speech_ms=64, pre_roll_ms=64, post_roll_ms=0))
    finals = [e for e in t.run(ListSource(_frames(pattern))) if isinstance(e, FinalResult)]
    assert len(finals) == 1
    assert 1 not in _kept_frame_ids(rec.final_audio)


def test_final_timestamps_are_stream_relative():
    pattern = [False] * 10 + [True] * 3 + [False] * 4
    rec = RecordingBackend()
    t = StreamingTranscriber(rec, PatternVAD(pattern), _cfg(pre_roll_ms=0, post_roll_ms=0))
    (final,) = [e for e in t.run(ListSource(_frames(pattern))) if isinstance(e, FinalResult)]
    onset_s = 10 * FRAME / 16000                                  # 0.32 s
    assert final.words[0].start == pytest.approx(onset_s)
    assert final.start == pytest.approx(onset_s)
    assert final.end == pytest.approx(onset_s + 0.1)


def test_vad_is_reset_at_the_start_of_every_run():
    vad = PatternVAD([])
    t = StreamingTranscriber(RecordingBackend(), vad, _cfg())
    list(t.run(ListSource([])))
    assert vad.resets == 1


# ---- LocalAgreement over a sliding window -----------------------------------

def test_local_agreement_handles_a_sliding_window():
    la = LocalAgreement()
    la.update("we are moving through".split())
    committed, _ = la.update("we are moving through the forest".split())
    assert committed == ["we", "are", "moving", "through"]
    # window slid: the hypothesis no longer starts at "we"
    committed, volatile = la.update("moving through the forest now".split())
    assert committed == ["we", "are", "moving", "through", "the", "forest"]
    assert volatile == ["now"]
    committed, volatile = la.update("through the forest now and".split())
    assert committed[-1] == "now" and volatile == ["and"]
    assert la.finalize() == "we are moving through the forest now and".split()


def test_local_agreement_tolerates_case_and_punctuation():
    la = LocalAgreement()
    la.update(["hello", "world"])
    committed, _ = la.update(["Hello,", "world."])
    assert len(committed) == 2


def test_partial_text_covers_the_whole_utterance_beyond_the_window():
    class SlidingBackend(StreamingBackend):
        """Transcript of the trailing window: one word per 512-sample frame."""
        words = [f"w{i}" for i in range(100)]
        def transcribe(self, audio, sample_rate, language, word_timestamps):
            end = int(audio[-1])                       # frame ids encode position
            start = int(audio[0])
            return BackendResult(text=" ".join(self.words[start - 1:end]))
    n = 40
    pattern = [True] * n + [False] * 4
    cfg = _cfg(window_interval_ms=32, partial_window_s=8 * FRAME / 16000,
               pre_roll_ms=0, post_roll_ms=0)
    t = StreamingTranscriber(SlidingBackend(), PatternVAD(pattern), cfg)
    partials = [e for e in t.run(ListSource(_frames(pattern))) if isinstance(e, PartialResult)]
    last = partials[-1]
    assert last.committed_prefix.split()[:3] == ["w0", "w1", "w2"]   # still starts at the top
    assert last.text.split()[-1] == f"w{n - 1}"


# ---- microphone queue --------------------------------------------------------

def test_mic_queue_is_bounded_and_counts_drops():
    mic = MicSource(frame_ms=32, max_queue_s=0.128)            # 4 frames
    q = queue.Queue(maxsize=mic._max_frames)
    for i in range(10):
        mic._enqueue(q, np.full(4, i, dtype=np.float32))
    assert q.qsize() == 4
    assert mic.stats.frames_dropped == 6
    items = [q.get_nowait() for _ in range(4)]
    assert [i for i, _ in items] == [6, 7, 8, 9]                 # newest kept
    assert [int(f[0]) for _, f in items] == [6, 7, 8, 9]


def test_mic_status_flags_are_recorded():
    class Status:
        input_overflow = True
        def __bool__(self): return True
        def __str__(self): return "input overflow"
    mic = MicSource()
    q = queue.Queue(maxsize=mic._max_frames)
    mic._enqueue(q, np.zeros(4, dtype=np.float32), Status())
    assert mic.stats.input_overflows == 1 and mic.stats.status_events == 1


# ---- packaging / config ------------------------------------------------------

def test_stt_light_modules_import_without_optional_deps():
    code = (
        "import sys\n"
        "for m in ('pysilero_vad', 'faster_whisper', 'sounddevice'):\n"
        "    sys.modules[m] = None\n"
        "import openvox.stt\n"
        "from openvox.stt import Config, FinalResult, ArraySource, STTEngine\n"
        "from openvox.stt.engine.transcriber import StreamingTranscriber\n"
        "print('OK')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


@pytest.mark.parametrize("kw", [dict(vad_threshold=1.5), dict(min_silence_ms=0),
                                dict(pre_roll_ms=-1), dict(device="tpu"),
                                dict(sample_rate=0)])
def test_config_rejects_out_of_range(kw):
    with pytest.raises(ValueError):
        Config(**kw)


def test_config_auto_language_means_detect():
    assert Config(language="auto").language is None


def test_config_load_rejects_unknown_keys(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('modle = "small"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="modle"):
        Config.load(path=str(f))


@pytest.mark.integration
def test_whisper_autotune_runs_once_and_is_reused(tmp_path, monkeypatch):
    pytest.importorskip("faster_whisper")
    from openvox.core import devices
    from openvox.stt.engine import tune
    monkeypatch.setenv("OPENVOX_CACHE_DIR", str(tmp_path))
    calls = []
    real = tune.tune_whisper
    monkeypatch.setattr(tune, "tune_whisper", lambda *a, **k: calls.append(a) or real(*a, **k))
    from openvox.stt.engine.faster_whisper_backend import FasterWhisperBackend
    b1 = FasterWhisperBackend("tiny", device="cpu", autotune="always")
    b2 = FasterWhisperBackend("tiny", device="cpu", autotune="always")
    assert len(calls) == 1
    assert "measured fastest" in b1.precision_reason
    assert b2.compute_type == b1.compute_type
    assert devices.lookup_tuned("cpu", "tiny", "speed") is not None
