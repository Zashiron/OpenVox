import numpy as np
import pytest

from openvox.audio.hal.adapters import ArrayCapture, MemoryPlayback
from openvox.audio.types import AudioFormat
from openvox.cli import main as cli_main
from openvox.core.config import load_config
from openvox.core.events import STTFinal, STTPartial
from openvox.core.runtime import Runtime
from openvox.integrations.daemon import (
    DaemonClient,
    OpenVoxDaemon,
    encode_audio_frame,
    decode_audio_frame,
    render_systemd_unit,
)
from openvox.integrations.ros2 import (
    MSG_DEFINITIONS,
    OpenVoxROSBridge,
    ROSAudioCaptureAdapter,
    ROSAudioPlaybackAdapter,
    SpeakGoal,
    TOPICS,
)
from openvox.stt.engine.backend import BackendResult, StreamingBackend
from openvox.tts.backend import TTSResult


class _EchoTTS:
    def stream_segments(self, segments, voice_id, speed):
        for _ in segments:
            yield TTSResult(np.full(1200, 0.05, np.float32), 24000)


class _StubSTT(StreamingBackend):
    def transcribe(self, audio, sample_rate, language, word_timestamps):
        return BackendResult(text="hello from soak")


class _EnergyVAD:
    def is_speech(self, frame):
        return float(np.max(np.abs(frame))) > 0.1
    def reset(self):
        pass


class _MemSocket:
    """In-memory stream socket pair for testing wire IPC in socket-restricted sandboxes."""

    def __init__(self, rx, tx, peer_close):
        self._rx = rx
        self._tx = tx
        self._peer_close = peer_close
        self._buf = bytearray()
        self._timeout = 5.0
        self._closed = False

    def settimeout(self, t):
        self._timeout = t

    def sendall(self, data: bytes):
        if self._closed:
            raise OSError("closed")
        self._tx.put(bytes(data))

    def recv(self, n: int) -> bytes:
        import queue
        while not self._buf:
            if self._closed:
                return b""
            try:
                chunk = self._rx.get(timeout=self._timeout or 5.0)
            except queue.Empty:
                raise TimeoutError("timed out")
            if chunk is None:
                return b""
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def close(self):
        if not self._closed:
            self._closed = True
            self._tx.put(None)
            self._rx.put(None)


def _mem_socketpair():
    import queue
    q1, q2 = queue.Queue(), queue.Queue()
    return _MemSocket(q1, q2, None), _MemSocket(q2, q1, None)


def test_daemon_ipc_roundtrip_and_events(tmp_path):
    cfg = load_config(overrides={"audio": {"aec": "none"}}, env={})
    cap = ArrayCapture(np.zeros(1600, np.float32), 16000)
    with Runtime(cfg, capture_device=cap, playback_factory=MemoryPlayback) as rt:
        rt.tts = lambda **kw: __import__("openvox.tts", fromlist=["TTSEngine"]).TTSEngine(
            backend=_EchoTTS(), runtime=rt, **kw
        )
        daemon = OpenVoxDaemon(rt, host="127.0.0.1", port=0)
        srv_sock, cli_sock = _mem_socketpair()
        daemon.attach_socket(srv_sock)
        try:
            with DaemonClient(sock=cli_sock) as client:
                h = client.call("health")
                assert h["state"] == "running"
                models = client.call("models.list")
                assert "installed" in models
                assert client.call("profiles.list") == []
                assert client.call("events.subscribe")["subscribed"] is True
                spk = client.call("speak", {"text": "Hello daemon."})
                assert "handle_id" in spk
                ev = client.read_event()
                assert ev["event"] == "PlaybackStateChanged"
                stp = client.call("stop", {"handle_id": spk["handle_id"]})
                assert stp["stopped"] == 1
        finally:
            daemon.stop()


def test_ipc_binary_audio_frame_roundtrip():
    pcm = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
    wire = encode_audio_frame(pcm, 16000, 1)
    # Strip 5-byte transport header to test decode_audio_frame
    sr, ch, decoded = decode_audio_frame(wire[5:])
    assert sr == 16000 and ch == 1
    np.testing.assert_allclose(decoded, pcm)


def test_ros2_bridge_topics_actions_diagnostics():
    published = []
    cfg = load_config(overrides={"audio": {"aec": "none"}}, env={})
    with Runtime(cfg, playback_factory=MemoryPlayback) as rt:
        rt.tts = lambda **kw: __import__("openvox.tts", fromlist=["TTSEngine"]).TTSEngine(
            backend=_EchoTTS(), runtime=rt, **kw
        )
        bridge = OpenVoxROSBridge(rt, publish_fn=lambda t, m: published.append((t, m))).start()
        rt.events.publish(STTPartial(text="hel", committed="", volatile="hel", utterance_id="u1", t_audio_end=0.2))
        rt.events.publish(STTFinal(text="hello", start=0.0, end=0.5, utterance_id="u1", language="en"))
        rt.events.flush(2.0)

        res = bridge.handle_speak_action(SpeakGoal(text="Testing ROS."))
        assert res.completed is True
        diag = bridge.build_diagnostics()
        assert diag.level == 0
        bridge.stop()

    topics_seen = [t for t, _ in published]
    assert TOPICS["stt_partial"] in topics_seen
    assert TOPICS["stt_final"] in topics_seen
    assert TOPICS["diagnostics"] in topics_seen
    assert "action/Speak.action" in MSG_DEFINITIONS

    # Audio topic adapters
    cap = ROSAudioCaptureAdapter()
    cap.open(AudioFormat(16000), frame_ms=20)
    cap.push(np.ones(640, np.float32), 16000)
    f = next(cap.frames())
    assert len(f.samples) == 320
    cap.close()

    sent = []
    pub = ROSAudioPlaybackAdapter(lambda a, sr: sent.append((len(a), sr)))
    pub.open(AudioFormat(24000))
    pub.write(np.zeros(480, np.float32))
    assert sent == [(480, 24000)]


def test_cli_new_commands_and_systemd(capsys):
    assert cli_main(["models", "catalog", "--json"]) == 0
    assert "openvox.tts.kokoro.v1_0" in capsys.readouterr().out
    assert cli_main(["bundle", "keygen"]) == 0
    assert "public_key" in capsys.readouterr().out
    assert cli_main(["daemon", "--print-systemd"]) == 0
    assert "ExecStart=" in capsys.readouterr().out
    assert "WantedBy=multi-user.target" in render_systemd_unit()


def test_deterministic_soak_multiple_turns_no_leak():
    sr = 16000
    utterance = np.concatenate([
        np.zeros(int(0.1 * sr), np.float32),
        np.full(int(0.25 * sr), 0.5, np.float32),
        np.zeros(int(0.6 * sr), np.float32),
    ])
    audio = np.tile(utterance, 15)
    cap = ArrayCapture(audio, sr, realtime=False)
    cfg = load_config(overrides={
        "audio": {"aec": "none", "capture_buffer_s": 30.0, "reader_lag_s": 25.0},
    }, env={})
    with Runtime(cfg, capture_device=cap, playback_factory=MemoryPlayback) as rt:
        stt = rt.stt(backend=_StubSTT(), vad=_EnergyVAD())
        tts = __import__("openvox.tts", fromlist=["TTSEngine"]).TTSEngine(
            backend=_EchoTTS(), runtime=rt
        )
        finals = [ev for ev in stt.stream() if not ev.is_partial]
        assert len(finals) == 15
        for f in finals:
            h = tts.say_stream(f.text)
            h.wait(2.0)
            assert h.done


def test_daemon_tcp_requires_the_token(tmp_path):
    """Loopback TCP is reachable by every local process: no token, no service."""
    import socket
    from openvox.audio.hal.adapters import MemoryPlayback, NullCapture
    from openvox.core.config import load_config
    from openvox.core.runtime import Runtime
    from openvox.integrations.daemon.protocol import encode_json_frame, read_frame
    cfg = load_config(env={}, overrides={"audio": {"aec": "none"}})
    with Runtime(cfg, capture_device=NullCapture(), playback_factory=MemoryPlayback) as rt:
        token_file = str(tmp_path / "token")
        daemon = OpenVoxDaemon(rt, host="127.0.0.1", port=0, token_path=token_file).start()
        try:
            addr = daemon.address
            raw = socket.create_connection(addr, timeout=5)            # no token
            raw.sendall(encode_json_frame({"protocol": 1, "id": 1, "method": "health"}))
            _, reply = read_frame(raw)
            assert reply["ok"] is False and reply["error"]["code"] == "unauthorized"
            raw.close()
            with pytest.raises(RuntimeError, match="unauthorized"):
                DaemonClient(addr, token="wrong")
            with DaemonClient(addr, token_path=token_file) as client:  # the owner's token
                assert "state" in client.call("health")
        finally:
            daemon.stop()


class _FakeSTT:
    """Publishes one final transcript, then idles until cancelled."""
    started = 0

    def __init__(self, rt):
        self._rt = rt

    def stream(self, cancel=None):
        import time
        from openvox.core.events import STTFinal
        type(self).started += 1
        self._rt.events.publish(STTFinal(text="hello world", start=0.0, end=1.0))
        yield "hello world"
        while not cancel.cancelled:
            time.sleep(0.01)
        type(self).stopped = True


def test_transcribe_stream_runs_one_shared_stt_loop_and_stops_with_the_last_client():
    import time
    cfg = load_config(overrides={"audio": {"aec": "none"}}, env={})
    _FakeSTT.started, _FakeSTT.stopped = 0, False
    with Runtime(cfg, capture_device=ArrayCapture(np.zeros(1600, np.float32), 16000),
                 playback_factory=MemoryPlayback) as rt:
        rt.stt = lambda **kw: _FakeSTT(rt)
        daemon = OpenVoxDaemon(rt, host="127.0.0.1", port=0)
        a_srv, a_cli = _mem_socketpair()
        b_srv, b_cli = _mem_socketpair()
        daemon.attach_socket(a_srv)
        daemon.attach_socket(b_srv)
        try:
            ca, cb = DaemonClient(sock=a_cli), DaemonClient(sock=b_cli)
            assert cb.call("transcribe_stream") == {"subscribed": True, "stream": "stt"}
            ev = cb.read_event()
            assert ev["event"] == "STTFinal" and ev["data"]["text"] == "hello world"
            assert ca.call("transcribe_stream")["subscribed"] is True
            assert _FakeSTT.started == 1                      # shared, not one per client
            cb.close()
            time.sleep(0.3)
            assert _FakeSTT.stopped is False                  # a still listens
            ca.close()
            deadline = time.monotonic() + 5
            while not _FakeSTT.stopped and time.monotonic() < deadline:
                time.sleep(0.02)
            assert _FakeSTT.stopped is True                   # last client gone: STT stops
        finally:
            daemon.stop()


@pytest.mark.integration
def test_raw_socket_client_drives_speak_and_transcribe_stream(tmp_path):
    """Spec 17 (Phase 5): a client written against the wire protocol alone
    (no OpenVox client code) authenticates over loopback TCP, hears real
    Whisper transcripts via transcribe_stream and has Kokoro speak."""
    import socket
    import time
    import wave
    from openvox.integrations.daemon.protocol import encode_json_frame, read_frame
    with wave.open("tests/stt/fixtures/hello_world.wav") as w:
        sr = w.getframerate()
        speech = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    audio = np.concatenate([np.zeros(sr // 2, np.float32), speech, np.zeros(sr * 2, np.float32)])
    cfg = load_config(env={}, overrides={
        "audio": {"aec": "none"},
        "stt": {"model": "tiny", "device": "cpu", "compute_type": "int8", "precision_autotune": "off"},
        "tts": {"device": "cpu"}})
    playback = MemoryPlayback()
    try:
        rt_cm = Runtime(cfg, capture_device=ArrayCapture(audio, sr, realtime=True),
                        playback_factory=lambda: playback)
    except Exception as exc:
        pytest.skip(f"runtime unavailable: {exc}")
    with rt_cm as rt:
        daemon = OpenVoxDaemon(rt, host="127.0.0.1", port=0,
                               token_path=str(tmp_path / "token")).start()
        raw = socket.create_connection(daemon.address, timeout=60)
        n = 0

        def call(method, params=None):
            nonlocal n
            n += 1
            raw.sendall(encode_json_frame({"protocol": 1, "id": n, "method": method,
                                           "params": params or {}}))
            while True:
                _, msg = read_frame(raw)
                if msg.get("id") == n:
                    assert msg["ok"], msg
                    return msg["result"]
                events.append(msg)

        events = []
        try:
            token = open(tmp_path / "token", encoding="ascii").read()
            assert call("auth", {"token": token}) == {"authenticated": True}
            assert call("transcribe_stream")["subscribed"] is True
            deadline = time.monotonic() + 60
            final = None
            while final is None and time.monotonic() < deadline:
                _, msg = read_frame(raw)
                events.append(msg)
                if msg.get("event") == "STTFinal":
                    final = msg["data"]["text"]
            assert final and "hello" in final.lower(), final
            spk = call("speak", {"text": "I heard you."})
            assert spk["handle_id"]
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                _, msg = read_frame(raw)
                if msg.get("event") == "PlaybackStateChanged" and \
                        msg["data"].get("new") in ("completed", "cancelled", "failed"):
                    assert msg["data"]["new"] == "completed", msg
                    break
            assert len(playback.audio) > 24000 * 0.3          # Kokoro really spoke
        finally:
            raw.close()
            daemon.stop()
