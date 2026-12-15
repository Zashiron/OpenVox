"""Regression tests for TTS defects found in the audit."""
import os
import sys
import threading
import types

import numpy as np
import pytest

from openvox.tts import models
from openvox.tts.backend import TTSResult
from openvox.tts.segment import split_text, iter_sentences
from openvox.tts.stream import SpeechHandle, _StreamPlayer


class _FakeStream:
    def __init__(self, **kw):
        self.kw = kw; self.writes = []; self.closed = False
    def start(self): pass
    def write(self, a): self.writes.append(np.asarray(a).copy())
    def abort(self): pass
    def stop(self): pass
    def close(self): self.closed = True


@pytest.fixture
def fake_sd(monkeypatch):
    holder = []
    mod = types.ModuleType("sounddevice")
    def OutputStream(**kw):
        s = _FakeStream(**kw); holder.append(s); return s
    mod.OutputStream = OutputStream
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    return holder


def test_synthesis_error_does_not_hang_wait(fake_sd):
    """A backend/LLM error mid-stream used to leave the player waiting for a
    finish() that never came, so wait() blocked forever."""
    class Boom:
        def stream_segments(self, segments, voice, speed):
            for i, _ in enumerate(segments):
                if i == 1:
                    raise RuntimeError("llm stream broke")
                yield TTSResult(np.zeros(8, dtype=np.float32), 24000)
    h = SpeechHandle(_StreamPlayer(24000, 4))
    h.start(Boom(), "af_heart", 1.0, iter(["one.", "two."]))
    result = {}
    def waiter():
        try:
            h.wait()
        except RuntimeError as exc:
            result["exc"] = exc
    th = threading.Thread(target=waiter, daemon=True)
    th.start()
    th.join(5)
    assert not th.is_alive(), "wait() hung after a synthesis error"
    assert "llm stream broke" in str(result.get("exc"))
    assert h.done is True


def test_spoken_text_tracks_played_segments(fake_sd):
    class Backend:
        def stream_segments(self, segments, voice, speed):
            for _ in segments:
                yield TTSResult(np.zeros(8, dtype=np.float32), 24000)
    h = SpeechHandle(_StreamPlayer(24000, 4))
    h.start(Backend(), "af_heart", 1.0, iter(["Hello there.", "How are you?"]))
    h.wait(5)
    assert h.spoken_text == "Hello there. How are you?"
    assert h.done is True


def test_upstream_text_iterator_is_closed_on_stop(fake_sd):
    closed = threading.Event()
    gate = threading.Event()
    waiting = threading.Event()
    def llm_chunks():
        try:
            yield "First."
            waiting.set()
            gate.wait(5)
            yield " Second."
        finally:
            closed.set()
    class Backend:
        def stream_segments(self, segments, voice, speed):
            for _ in segments:
                yield TTSResult(np.zeros(8, dtype=np.float32), 24000)
    h = SpeechHandle(_StreamPlayer(24000, 4))
    h.start(Backend(), "af_heart", 1.0, llm_chunks())
    assert waiting.wait(5)
    h.stop()
    gate.set()
    h.wait(5)
    assert closed.wait(5), "the LLM stream was left open after stop()"


def test_mismatched_chunk_rate_is_resampled(fake_sd):
    p = _StreamPlayer(24000, 4)
    p.start()
    p.put(np.ones(1000, dtype=np.float32), 48000)
    p.finish()
    p.wait_drain(5)
    (written,) = fake_sd[0].writes
    assert len(written) == 500                    # 48 kHz -> 24 kHz


def test_player_start_failure_closes_stream(monkeypatch):
    holder = []
    class Bad(_FakeStream):
        def start(self): raise RuntimeError("no device")
    mod = types.ModuleType("sounddevice")
    mod.OutputStream = lambda **kw: holder.append(Bad(**kw)) or holder[-1]
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    with pytest.raises(RuntimeError, match="no device"):
        _StreamPlayer(24000, 4).start()
    assert holder[0].closed is True


# ---- sentence segmentation ---------------------------------------------------

def test_split_keeps_abbreviations_and_initials_together():
    text = "Dr. Smith met J. R. R. Tolkien at 3.14 p.m. today. It was fun!"
    assert split_text(text) == ["Dr. Smith met J. R. R. Tolkien at 3.14 p.m. today.",
                                "It was fun!"]


def test_streaming_split_keeps_abbreviations_together():
    out = list(iter_sentences(["Hi Mr. ", "Jones. How", " are you? ok"]))
    assert out == ["Hi Mr. Jones.", "How are you?", "ok"]


def test_split_handles_ellipsis_and_mixed_terminators():
    assert split_text("Wait... what?! Yes.") == ["Wait...", "what?!", "Yes."]


# ---- model assets --------------------------------------------------------------

def test_offline_mode_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENVOX_OFFLINE", "1")
    def boom(*a, **k):
        raise AssertionError("network used in offline mode")
    monkeypatch.setattr(models.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="OPENVOX_OFFLINE"):
        models._download_if_missing("http://example.com/x", str(tmp_path / "x.bin"))


def test_truncated_existing_asset_is_rejected(tmp_path):
    dest = tmp_path / "model.onnx"
    dest.write_bytes(b"x" * 10)
    with pytest.raises(RuntimeError, match="truncated"):
        models._download_if_missing("http://invalid.invalid/x", str(dest), min_bytes=1000)


class _Resp:
    def __init__(self, data): self._d = data; self._done = False
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self, n=-1):
        if self._done:
            return b""
        self._done = True
        return self._d


def test_download_records_digest_and_detects_change(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout=None: _Resp(b"a" * 64))
    dest = tmp_path / "voices.bin"
    models._download_if_missing("http://example.com/v", str(dest), min_bytes=10)
    assert dest.read_bytes() == b"a" * 64
    assert (tmp_path / "voices.bin.sha256").exists()
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".part")]
    dest.write_bytes(b"a" * 32)                          # modified after download
    with pytest.raises(RuntimeError, match="changed size"):
        models._download_if_missing("http://example.com/v", str(dest), min_bytes=10)


def test_download_rejects_wrong_pinned_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout=None: _Resp(b"b" * 64))
    dest = tmp_path / "m.bin"
    with pytest.raises(RuntimeError, match="SHA-256"):
        models._download_if_missing("http://example.com/m", str(dest), sha256="0" * 64)
    assert not dest.exists()


# ---- cloned voices are not reloaded on every call ---------------------------

def test_cloned_voice_backend_is_reused_across_calls(tmp_path, monkeypatch):
    from openvox.tts.config import TTSConfig
    from openvox.tts.engine import TTSEngine
    import openvox.tts.engine as em
    created = []
    def fake_resolve(voice, kokoro, device):
        created.append(voice)
        return object(), "__cloned__"
    monkeypatch.setattr(em, "resolve_voice", fake_resolve)
    eng = TTSEngine.__new__(TTSEngine)
    eng._config = TTSConfig(device="cpu")
    eng._backend = object()
    prof = tmp_path / "alice.ovx"
    prof.write_bytes(b"x")
    b1, _ = eng._resolve(str(prof))
    b2, _ = eng._resolve(str(prof))
    assert b1 is b2 and len(created) == 1
