"""Regression tests for agent defects found in the audit."""
import io
import json
import threading
import time

import pytest

from openvox.agent.agent import VoiceAgent
from openvox.agent.config import AgentConfig
from openvox.agent.llm import _messages, ollama, openai_compatible
from openvox.agent.turn import Turn


class _Ev:
    def __init__(self, partial, text): self.is_partial = partial; self.text = text


class _ScriptSTT:
    def __init__(self, utterances): self._u = list(utterances)
    def stream(self, source=None):
        if self._u:
            yield _Ev(False, self._u.pop(0))


class _Handle:
    def __init__(self): self._e = threading.Event(); self.stopped = False
    def stop(self): self.stopped = True; self._e.set()
    def wait(self, timeout=None): self._e.wait(timeout)
    def release(self): self._e.set()


class _FakeTTS:
    def say_stream(self, text, voice=None):
        if not isinstance(text, str):
            text = "".join(text)
        h = _Handle(); h.release(); return h


def test_current_user_message_reaches_llm_exactly_once():
    sent = []
    def llm(text, history):
        sent.append(_messages(history, text))
        return "ok"
    ag = VoiceAgent(llm=llm, stt=_ScriptSTT(["first", "second", "bye"]), tts=_FakeTTS(),
                    config=AgentConfig(barge_in=False, stop_phrase="bye"))
    ag.run()
    first, second = sent
    assert [m["content"] for m in first] == ["first"]
    assert [m["content"] for m in second] == ["first", "ok", "second"]
    for msgs in sent:
        users = [m["content"] for m in msgs if m["role"] == "user"]
        assert len(users) == len(set(users))          # no duplicated user turn


def test_failed_turn_leaves_history_consistent():
    def llm(text, history):
        if text == "boom":
            raise RuntimeError("nope")
        return "ok"
    ag = VoiceAgent(llm=llm, stt=_ScriptSTT(["boom", "hi", "bye"]), tts=_FakeTTS(),
                    config=AgentConfig(barge_in=False, stop_phrase="bye"))
    ag.run()
    # the failed turn left no dangling user message: roles strictly alternate
    assert [(t.role, t.text) for t in ag._history] == [("user", "hi"), ("assistant", "ok")]


def test_barge_in_still_works_after_an_early_blip():
    """A short blip that ends (final) before the debounce must not disable
    barge-in for the rest of playback (it used to stop the watcher)."""
    proceed = threading.Event()
    class STT:
        def stream(self, source=None):
            yield _Ev(True, "u")          # blip partial
            yield _Ev(False, "u")         # blip final, before the debounce
            proceed.wait(2)
            yield _Ev(True, "wait")       # real speech...
            time.sleep(0.1)
            yield _Ev(True, "wait a")     # ...still going past the debounce
            yield _Ev(False, "wait a second")
    ag = VoiceAgent(llm=lambda t, h: "x", stt=STT(), tts=object(),
                    config=AgentConfig(barge_in=True, barge_in_debounce_s=0.05))
    h = _Handle()
    orig_wait = h.wait
    def wait(timeout=None):
        threading.Timer(0.1, proceed.set).start()
        orig_wait(5)
    h.wait = wait
    import openvox.stt.audio.sources as src
    class _NoMic:
        def close(self): pass
    old = src.MicSource
    src.MicSource = lambda *a, **k: _NoMic()
    try:
        out = ag._watch_barge_in(h)
    finally:
        src.MicSource = old
    assert h.stopped is True
    assert out == "wait a second"


def test_interrupted_turn_records_only_what_was_heard(monkeypatch):
    class _HeardHandle(_Handle):
        spoken_text = "First sentence."
    class TTS:
        def say_stream(self, text, voice=None):
            return _HeardHandle()
    ag = VoiceAgent(llm=lambda t, h: "x", stt=_ScriptSTT([]), tts=TTS(),
                    config=AgentConfig(barge_in=True))
    monkeypatch.setattr(ag, "_watch_barge_in", lambda handle: "stop")
    spoken, interrupt = ag._speak_and_watch("First sentence. Second sentence never played.")
    assert interrupt == "stop"
    assert spoken == "First sentence."


class _FakeResp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_ollama_stream_error_is_raised(monkeypatch):
    body = (json.dumps({"message": {"content": "Hi"}}) + "\n"
            + json.dumps({"error": "model not found"}) + "\n").encode()
    monkeypatch.setattr("openvox.agent.llm._open",
                        lambda req, timeout=None: _FakeResp(body))
    with pytest.raises(RuntimeError, match="model not found"):
        list(ollama(model="m")("hi", []))


def test_openai_malformed_line_raises_clear_error(monkeypatch):
    body = b"data: {not json\n\n"
    monkeypatch.setattr("openvox.agent.llm._open",
                        lambda req, timeout=None: _FakeResp(body))
    with pytest.raises(RuntimeError, match="malformed"):
        list(openai_compatible(base_url="http://localhost:1/v1")("hi", []))


def test_system_prompt_is_first():
    msgs = _messages([Turn("user", "a"), Turn("assistant", "b")], "c", system="be brief")
    assert msgs[0] == {"role": "system", "content": "be brief"}
    assert [m["content"] for m in msgs[1:]] == ["a", "b", "c"]


def test_agent_config_rejects_bad_on_error():
    with pytest.raises(ValueError):
        AgentConfig(on_error="ignore")
