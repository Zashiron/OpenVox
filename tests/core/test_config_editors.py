import io
import json

import pytest

from openvox.cli import build_parser, main as cli_main
from openvox.cli.config_dash import ConfigDashboardServer, _DASHBOARD_HTML
from openvox.cli.config_tui import run_config_cli
from openvox.core.config import OpenVoxConfig, load_config
from openvox.core.config_schema import (
    describe_schema,
    diff_config,
    get_config_value,
    save_config,
    set_config_value,
    update_config,
)
from openvox.core.errors import ConfigError


def test_unified_schema_covers_all_sections_and_auto_device():
    cfg = OpenVoxConfig()
    schema = describe_schema(cfg)
    names = [s["section"] for s in schema]
    assert names == [
        "runtime", "audio", "models", "profiles", "daemon", "logging",
        "stt", "tts", "clone", "enroll", "enhance", "agent",
    ]
    # Every engine accepts device="auto"
    updated = update_config(cfg, {
        "stt": {"device": "auto"},
        "tts": {"device": "auto"},
        "clone": {"device": "auto"},
        "enroll": {"device": "auto"},
        "enhance": {"device": "auto"},
    })
    assert updated.clone.device == "auto"
    assert updated.enroll.device == "auto"
    assert updated.enhance.device == "auto"


def test_set_save_and_diff_config_roundtrip(tmp_path):
    cfg = OpenVoxConfig()
    cfg2 = set_config_value(cfg, "tts.speed", "1.35")
    cfg2 = set_config_value(cfg2, "stt.language", "auto")
    assert cfg2.tts.speed == pytest.approx(1.35)
    assert cfg2.stt.language is None

    diffs = diff_config(cfg2)
    assert "tts.speed" in diffs and "stt.language" in diffs

    p = tmp_path / "openvox.toml"
    save_config(cfg2, p)
    reloaded = load_config(p, env={})
    assert reloaded.as_dict() == cfg2.as_dict()

    with pytest.raises(ConfigError):
        set_config_value(cfg, "runtime.policy", "sovereign")  # allow_download is still True


def test_cli_parser_config_modes_and_daemon_compat():
    a1 = build_parser().parse_args(["--config", "cli", "--file", "my.toml"])
    assert a1.config_mode == "cli" and a1.config_file == "my.toml"

    a2 = build_parser().parse_args(["--config", "dash", "--port", "9001", "--no-browser"])
    assert a2.config_mode == "dash" and a2.dash_port == 9001 and a2.no_browser is True

    a3 = build_parser().parse_args(["daemon", "--config", "daemon.toml"])
    assert a3.command == "daemon" and a3.config == "daemon.toml" and a3.config_mode is None


def test_interactive_cli_editor_edits_validates_and_saves(tmp_path):
    target = tmp_path / "openvox.toml"
    commands = iter([
        "tts",                  # enter [tts] section
        "set speed 9.0",        # invalid range -> rejected without crash
        "set speed 1.4",        # valid
        "back",
        "set stt.model base",
        "diff",
        "check",
        "save",
        "quit",
    ])
    out = []
    rc = run_config_cli(target, input_fn=lambda _: next(commands), output_fn=out.append)
    assert rc == 0
    joined = "\n".join(out)
    assert "error:" in joined
    assert "Saved configuration" in joined
    loaded = load_config(target, env={})
    assert loaded.tts.speed == pytest.approx(1.4)
    assert loaded.stt.model == "base"


def test_cli_entrypoint_config_cli_and_set_get(tmp_path, monkeypatch, capsys):
    target = tmp_path / "cfg.toml"
    assert cli_main(["config", "set", "agent.barge_in", "false", "--target", str(target)]) == 0
    assert cli_main(["config", "get", "agent.barge_in", "--target", str(target)]) == 0
    assert "False" in capsys.readouterr().out

    # --config cli dispatches to run_config_cli
    monkeypatch.setattr("builtins.input", lambda _: "quit")
    assert cli_main(["--config", "cli", "--file", str(target)]) == 0


def test_cli_entrypoint_config_dash_dispatch(tmp_path, monkeypatch):
    seen = {}

    def fake_dash(path=None, *, host="127.0.0.1", port=8770, open_browser=True):
        seen["path"] = path
        seen["port"] = port
        seen["open_browser"] = open_browser
        return 0

    monkeypatch.setattr("openvox.cli.config_dash.run_config_dashboard", fake_dash)
    rc = cli_main(["--config", "dash", "--file", str(tmp_path / "x.toml"), "--port", "8899", "--no-browser"])
    assert rc == 0
    assert seen["port"] == 8899 and seen["open_browser"] is False


def test_config_dashboard_server_endpoints(tmp_path):
    target = tmp_path / "dash.toml"
    srv = ConfigDashboardServer(target, host="127.0.0.1", port=0)

    # Test every endpoint through handle_request (and live HTTP when sockets are permitted)
    code, ctype, html = srv.handle_request("GET", "/")
    assert code == 200 and "text/html" in ctype
    assert b"OpenVox Configuration Dashboard" in html

    code, _, schema_raw = srv.handle_request("GET", "/api/schema")
    assert code == 200
    assert len(json.loads(schema_raw.decode("utf-8"))["schema"]) == 12

    code, _, err_raw = srv.handle_request("POST", "/api/validate", {"config": {"tts": {"speed": 99.0}}})
    assert code == 400 and "error" in json.loads(err_raw.decode("utf-8"))

    code, _, save_raw = srv.handle_request("POST", "/api/config", {"config": {"tts": {"speed": 1.25}}})
    assert code == 200 and json.loads(save_raw.decode("utf-8"))["ok"] is True
    assert load_config(target, env={}).tts.speed == pytest.approx(1.25)

    code, _, reset_raw = srv.handle_request("POST", "/api/reset", {"scope": "tts", "config": {"tts": {"speed": 1.25}}})
    assert code == 200 and json.loads(reset_raw.decode("utf-8"))["config"]["tts"]["speed"] == 1.0

    # Live HTTP: the page and API need the token; other sites cannot supply it.
    import urllib.error
    import urllib.request
    srv.start()
    try:
        def get(path, headers=None):
            req = urllib.request.Request(srv.base_url + path, headers=headers or {})
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code

        def post(path, body, headers):
            req = urllib.request.Request(srv.base_url + path, data=body, method="POST",
                                         headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status
            except urllib.error.HTTPError as exc:
                return exc.code

        tok = {"X-OpenVox-Token": srv.token}
        assert get("api/config", tok) == 200
        assert get("?token=" + srv.token) == 200
        assert get("api/config") == 403                                  # no token
        assert get("") == 403
        assert get("api/config", {**tok, "Host": "evil.example:8770"}) == 403  # DNS rebinding
        # cross-site "simple" POST (text/plain, no custom header) must not save
        forged = json.dumps({"config": {"tts": {"speed": 0.5}}}).encode()
        assert post("api/config", forged, {"Content-Type": "text/plain"}) == 403
        assert load_config(target, env={}).tts.speed == pytest.approx(1.25)
    finally:
        srv.stop()


def test_config_dashboard_rejects_non_loopback_host(tmp_path):
    with pytest.raises(ValueError, match="loopback"):
        ConfigDashboardServer(tmp_path / "x.toml", host="0.0.0.0")
