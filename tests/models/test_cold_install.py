"""Phase 5 acceptance: cold install of a machine from a signed bundle with
networking disabled, then a full voice-agent session (real Whisper, real
Kokoro) that never touches the network; and any tampered byte in an
installed model is refused before use.

The "connected machine" bundles models from this machine's engine caches;
the "air-gapped machine" starts from an empty cache, an empty Hugging Face
home and an empty model store, in sovereign mode, with outbound sockets and
DNS blocked in-process."""
import os
import socket
import threading
import wave

import numpy as np
import pytest

from openvox.models.local import KOKORO_ID, whisper_id

pytestmark = pytest.mark.integration

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "stt", "fixtures", "hello_world.wav")


@pytest.fixture(scope="module")
def signed_bundle(tmp_path_factory):
    from openvox.core.audit import AuditLog
    from openvox.models.bundle import create_bundle, generate_keypair
    from openvox.models.local import import_model
    from openvox.models.store import ModelStore
    from openvox.core.errors import ModelNotProvisioned
    work = tmp_path_factory.mktemp("connected")
    store = ModelStore(work / "store", audit=AuditLog(str(work / "audit.jsonl")))
    try:
        for mid in (whisper_id("tiny"), KOKORO_ID):
            import_model(mid, store=store, allow_fetch=False)
    except (ModelNotProvisioned, ImportError) as exc:
        pytest.skip(f"models not cached on this machine: {exc}")
    sk, pk = generate_keypair()
    bundle = create_bundle(store, [whisper_id("tiny"), KOKORO_ID], work / "voice.ovxbundle",
                           private_key=sk)
    return bundle, pk


@pytest.fixture
def air_gapped(tmp_path, monkeypatch):
    """Empty caches + sovereign env + outbound network blocked; yields the
    list of blocked attempts (must stay empty)."""
    attempts = []
    monkeypatch.setenv("OPENVOX_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    monkeypatch.setenv("OPENVOX_LOGGING_AUDIT_PATH", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("OPENVOX_RUNTIME_POLICY", "sovereign")
    monkeypatch.setenv("OPENVOX_OFFLINE", "1")

    def loopback(addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        return isinstance(host, str) and (host in ("localhost", "::1") or host.startswith("127."))

    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def connect(self, addr):
        if self.family == getattr(socket, "AF_UNIX", None) or loopback(addr):
            return real_connect(self, addr)
        attempts.append(addr)
        raise OSError("network disabled for the air-gapped test")

    def connect_ex(self, addr):
        if self.family == getattr(socket, "AF_UNIX", None) or loopback(addr):
            return real_connect_ex(self, addr)
        attempts.append(addr)
        return 10051                                   # network unreachable

    def getaddrinfo(host, *a, **k):
        if host not in (None, "localhost") and not str(host).startswith("127.") and host != "::1":
            attempts.append(("dns", host))
            raise socket.gaierror("network disabled for the air-gapped test")
        return real_getaddrinfo(host, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return attempts


def _install(signed_bundle, store_dir):
    from openvox.models.bundle import install_bundle
    from openvox.models.store import ModelStore
    bundle, pk = signed_bundle
    return install_bundle(ModelStore(store_dir), bundle, trusted_keys=[pk], sovereign=True)


def _hello():
    with wave.open(FIXTURE) as w:
        sr = w.getframerate()
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return np.concatenate([np.zeros(sr // 2, np.float32), audio, np.zeros(sr * 2, np.float32)]), sr


def test_cold_install_from_signed_bundle_then_offline_agent_session(signed_bundle, air_gapped, tmp_path):
    from openvox.audio.hal.adapters import ArrayCapture, MemoryPlayback
    from openvox.core.config import load_config
    from openvox.core.runtime import Runtime
    store_dir = tmp_path / "store"
    installed = _install(signed_bundle, store_dir)
    assert {m.manifest.model_id for m in installed} == {whisper_id("tiny"), KOKORO_ID}
    assert not os.path.exists(tmp_path / "cache" / "tts" / "models" / "kokoro-v1.0.onnx")

    cfg = load_config(env={}, overrides={
        "runtime": {"policy": "sovereign"},
        "models": {"allow_download": False, "store_dir": str(store_dir)},
        "audio": {"aec": "none"},
        "stt": {"model": "tiny", "device": "cpu", "compute_type": "int8", "precision_autotune": "off"},
        "tts": {"device": "cpu"},
        "agent": {"barge_in": False},
    })
    audio, sr = _hello()
    heard, said = [], []
    playback = MemoryPlayback()
    with Runtime(cfg, capture_device=ArrayCapture(audio, sr), playback_factory=lambda: playback) as rt:
        stt, tts = rt.stt(), rt.tts()
        assert stt._backend.model_path.startswith(str(store_dir))      # Whisper from the store
        agent = rt.agent(lambda text, history: "Hello from an offline machine.",
                         stt=stt, tts=tts, on_user_text=heard.append,
                         on_agent_text=lambda t: (said.append(t), agent.stop()))
        th = threading.Thread(target=agent.run, daemon=True)
        th.start()
        th.join(120)
        assert not th.is_alive(), "agent session did not finish"
    assert heard and "hello" in heard[0].lower(), heard
    assert said == ["Hello from an offline machine."]
    assert len(playback.audio) > 24000 * 0.5                           # Kokoro really spoke
    assert air_gapped == [], f"network was attempted: {air_gapped}"


def test_tampered_model_byte_is_refused_before_use(signed_bundle, air_gapped, tmp_path, monkeypatch):
    from openvox.core.errors import ModelIntegrityError
    store_dir = tmp_path / "store"
    _install(signed_bundle, store_dir)
    monkeypatch.setenv("OPENVOX_MODELS_STORE_DIR", str(store_dir))
    onnx = store_dir / KOKORO_ID / "1.0" / "kokoro-v1.0.onnx"
    with open(onnx, "r+b") as fh:                       # flip one byte; size unchanged
        fh.seek(os.path.getsize(onnx) // 2)
        b = fh.read(1)
        fh.seek(-1, 1)
        fh.write(bytes([b[0] ^ 0x01]))
    from openvox.tts.models import ensure_assets
    with pytest.raises(ModelIntegrityError, match="sha256"):
        ensure_assets()
    assert air_gapped == []
