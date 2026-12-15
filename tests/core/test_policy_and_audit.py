import json
import socket

import pytest

from openvox.core.audit import AuditLog
from openvox.core.cancel import CancelToken
from openvox.core.config import load_config
from openvox.core.errors import CancelledError, PolicyError
from openvox.core.policy import is_loopback_url, require_loopback_url, require_network_allowed
from openvox.core.runtime import Runtime


def test_cancel_token_lifecycle_and_callbacks():
    tok = CancelToken("user stopped")
    seen = []
    tok.on_cancel(lambda: seen.append("cb1"))
    assert not tok.cancelled
    assert tok.cancel() is True
    assert tok.cancel() is False
    assert tok.cancelled
    tok.on_cancel(lambda: seen.append("cb2"))
    assert seen == ["cb1", "cb2"]
    with pytest.raises(CancelledError, match="user stopped"):
        tok.raise_if_cancelled()


def test_loopback_url_policy():
    assert is_loopback_url("http://localhost:11434")
    assert is_loopback_url("http://127.0.0.1:8080/v1")
    assert is_loopback_url("http://[::1]:8080/v1")
    assert is_loopback_url("unix:///run/openvox.sock")
    assert not is_loopback_url("https://api.openai.com/v1")
    assert not is_loopback_url("http://192.168.1.50:11434")
    with pytest.raises(PolicyError):
        require_loopback_url("https://api.example.com/v1", sovereign=True)
    with pytest.raises(PolicyError):
        require_network_allowed("model download", sovereign=True)


def test_sovereign_runtime_locks_config_and_blocks_sockets(monkeypatch, tmp_path):
    cfg = load_config(overrides={
        "runtime": {"policy": "sovereign"},
        "models": {"allow_download": False, "cache_dir": str(tmp_path)},
        "logging": {"audit_path": str(tmp_path / "audit.jsonl")},
    }, env={})

    def _no_network(*args, **kwargs):
        raise AssertionError("sovereign mode attempted outbound network")

    monkeypatch.setattr(socket, "create_connection", _no_network)
    with Runtime(cfg) as rt:
        assert rt.sovereign
        with pytest.raises(PolicyError, match="read-only"):
            rt.config.stt.language = "fr"


def test_audit_log_filters_audio_and_transcripts(tmp_path):
    p = tmp_path / "audit.jsonl"
    alog = AuditLog(p)
    entry = alog.record(
        "clone.synthesize",
        profile_id="abc123",
        audio=b"secret-pcm",
        transcript="never log this",
        text="never log this either",
    )
    assert "audio" not in entry and "transcript" not in entry and "text" not in entry
    lines = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["profile_id"] == "abc123"
    assert alog.read(10)[0]["event"] == "clone.synthesize"


def test_sovereign_runtime_can_build_engines_but_not_mutate_config():
    """The read-only config guard must not stop a sovereign runtime from
    creating its engines (each gets its own copy of its section)."""
    from openvox.audio.hal.adapters import MemoryPlayback, NullCapture
    from openvox.core.config import load_config
    from openvox.core.errors import PolicyError
    from openvox.core.runtime import Runtime
    cfg = load_config(env={}, overrides={"runtime": {"policy": "sovereign"},
                                         "models": {"allow_download": False},
                                         "audio": {"aec": "none"}})
    with Runtime(cfg, capture_device=NullCapture(), playback_factory=MemoryPlayback) as rt:
        stt = rt.stt(backend=object(), vad=object())
        assert stt.config.model == cfg.stt.model
        with pytest.raises(PolicyError):
            rt.config.stt.model = "tiny"
