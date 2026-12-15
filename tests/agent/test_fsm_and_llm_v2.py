import io
import threading
import time

import pytest

from openvox.agent.agent import VoiceAgent
from openvox.agent.config import AgentConfig
from openvox.agent.fsm import AgentState, AgentStateMachine
from openvox.agent.llm import ollama, openai_compatible
from openvox.agent.turn import ConversationHistory, Turn
from openvox.core.cancel import CancelToken
from openvox.core.errors import PolicyError
from openvox.core.events import AgentStateChanged, EventBus


def test_agent_fsm_transitions_and_events():
    bus = EventBus()
    events = []
    bus.subscribe(events.append, AgentStateChanged)
    states = []
    fsm = AgentStateMachine(events=bus, session_id="s1", on_state=states.append)
    assert fsm.state is AgentState.IDLE
    fsm.transition(AgentState.LISTENING)
    fsm.transition(AgentState.THINKING)
    fsm.transition(AgentState.SPEAKING)
    fsm.transition(AgentState.INTERRUPTED)
    fsm.transition(AgentState.STOPPING)
    fsm.transition(AgentState.SHUTDOWN)
    with pytest.raises(ValueError, match="invalid agent transition"):
        fsm.transition(AgentState.LISTENING)
    bus.flush(2.0)
    bus.close()
    assert states == ["listening", "thinking", "speaking", "interrupted"]
    assert [e.new for e in events] == ["listening", "thinking", "speaking", "interrupted", "stopping", "shutdown"]


def test_conversation_history_char_budget_and_interrupted_flag():
    hist = ConversationHistory(max_turns=10, max_chars=15)
    hist.append(Turn("user", "12345678"))
    hist.append(Turn("assistant", "12345678", interrupted=True))
    # Total = 16 > 15 -> oldest trimmed
    assert len(hist) == 1
    assert hist[0].interrupted is True


def test_agent_stop_shuts_down_cleanly():
    gate = threading.Event()

    class _BlockingSTT:
        def stream(self, source=None):
            gate.wait(2.0)
            if False:
                yield

    class _NoTTS:
        def say_stream(self, text, voice=None):
            raise AssertionError("should not speak")

    ag = VoiceAgent(llm=lambda t, h: "x", stt=_BlockingSTT(), tts=_NoTTS(),
                    config=AgentConfig(barge_in=False))
    th = threading.Thread(target=ag.run, daemon=True)
    th.start()
    time.sleep(0.05)
    ag.stop()
    gate.set()
    th.join(2.0)
    assert not th.is_alive()
    assert ag.state is AgentState.SHUTDOWN


def test_llm_sovereign_blocks_remote_url_and_cancel_closes_stream(monkeypatch):
    monkeypatch.setenv("OPENVOX_RUNTIME_POLICY", "sovereign")
    with pytest.raises(PolicyError, match="loopback"):
        list(openai_compatible("https://api.openai.com/v1")("hi", []))
    with pytest.raises(PolicyError, match="loopback"):
        list(ollama("m", host="http://192.168.1.10:11434")("hi", []))

    monkeypatch.delenv("OPENVOX_RUNTIME_POLICY", raising=False)
    closed = {"flag": False}

    class _SlowResp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def close(self):
            closed["flag"] = True
            super().close()

    body = b'{"message":{"content":"a"}}\n{"message":{"content":"b"}}\n'
    monkeypatch.setattr("openvox.agent.llm._open",
                        lambda req, timeout=None: _SlowResp(body))
    tok = CancelToken()
    it = ollama("m")("hi", [], cancel=tok)
    assert next(it) == "a"
    tok.cancel("barge-in")
    assert closed["flag"] is True
    assert list(it) == []


def test_llm_client_refuses_redirects():
    """A loopback endpoint that redirects must not move the request (and its
    API key) to another host."""
    import http.server
    import threading
    from openvox.agent.llm import openai_compatible
    seen = []

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))   # else Windows resets
            self.send_response(302)
            self.send_header("Location", "http://example.invalid/steal")
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = openai_compatible(f"http://127.0.0.1:{srv.server_port}/v1", api_key="secret")
        with pytest.raises(RuntimeError, match="redirect"):
            "".join(llm("hi", []))
    finally:
        srv.shutdown()
    assert len(seen) == 1
