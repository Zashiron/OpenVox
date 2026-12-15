import numpy as np
import pytest

from openvox.stt.diarize import SpeakerTracker


class _Table:
    """Embeds by the audio's first sample: a stand-in for the voice encoder."""
    def __init__(self, vectors):
        self.v = {k: np.asarray(x, np.float32) / np.linalg.norm(x) for k, x in vectors.items()}

    def embed(self, audio):
        return self.v[int(audio[0])]


def _a(key, seconds=1.0):
    a = np.zeros(int(16000 * seconds), np.float32)
    a[0] = key
    return a


def test_tracker_labels_new_and_returning_speakers():
    emb = _Table({1: [1, 0, 0], 2: [0, 1, 0], 3: [0.95, 0.1, 0]})
    tr = SpeakerTracker(emb, threshold=0.8)
    assert [tr.assign(_a(k)) for k in (1, 2, 1, 3, 2)] == \
        ["speaker_1", "speaker_2", "speaker_1", "speaker_1", "speaker_2"]


def test_short_utterances_get_no_label_and_enrolled_names_win():
    emb = _Table({1: [1, 0], 2: [0, 1]})
    tr = SpeakerTracker(emb, threshold=0.8)
    tr.enroll("alice", _a(1, 3.0))
    assert tr.assign(_a(1, 0.3)) is None
    assert tr.assign(_a(1)) == "alice" and tr.assign(_a(2)) == "speaker_1"
    tr.reset()
    assert tr.speakers == ["alice"]


def test_max_speakers_caps_new_labels():
    emb = _Table({i: np.eye(4)[i] for i in range(4)})
    tr = SpeakerTracker(emb, threshold=0.9, max_speakers=2)
    labels = {tr.assign(_a(i)) for i in range(4)}
    assert labels == {"speaker_1", "speaker_2"}


def test_transcriber_attaches_the_speaker_to_result_and_words():
    from openvox.stt.config import Config
    from openvox.stt.engine.transcriber import StreamingTranscriber
    from openvox.stt.engine.backend import BackendResult
    from openvox.stt.events import WordTiming

    class Backend:
        def transcribe(self, audio, sample_rate, language, word_timestamps=True, **kw):
            return BackendResult(text="hi there", words=[WordTiming("hi", 0.0, 0.2, 0.9),
                                                         WordTiming("there", 0.2, 0.5, 0.9)],
                                 language="en")

    class Vad:
        def reset(self):
            pass

    t = StreamingTranscriber(Backend(), Vad(), Config())
    t.speakers = SpeakerTracker(_Table({1: [1, 0]}), threshold=0.8)
    from openvox.stt.engine.local_agreement import LocalAgreement
    res = t._finalize([_a(1, 1.0)], LocalAgreement(), 0, "u1")
    assert res.speaker == "speaker_1" and {w.speaker for w in res.words} == {"speaker_1"}


@pytest.mark.integration
def test_real_encoder_separates_distinct_voices():
    from openvox.eval import quality as q
    from openvox.stt.diarize import VoiceEncoderEmbedder
    from openvox.tts import TTSEngine
    try:
        emb = VoiceEncoderEmbedder("cpu")
        tts = TTSEngine(device="cpu")
    except Exception as exc:
        pytest.skip(f"models unavailable: {exc}")
    tr = SpeakerTracker(emb)
    labels, truth = [], []
    for i in range(3):
        for v in ("af_heart", "am_michael", "bf_emma"):
            r = tts.synthesize(q.CORPUS[i], voice=v)
            labels.append(tr.assign(q._resample(np.asarray(r.audio, np.float32), r.sample_rate, 16000)))
            truth.append(v)
    assert len(set(labels)) == 3
    assert all(len({l for l, t in zip(labels, truth) if t == v}) == 1 for v in set(truth))
