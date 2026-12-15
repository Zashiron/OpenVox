import warnings

import pytest

from openvox.cli import to_toml
from openvox.core.config import OpenVoxConfig, load_config
from openvox.core.errors import ConfigError


def _write(tmp_path, text):
    p = tmp_path / "openvox.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_cover_every_section():
    cfg = load_config(env={})
    assert cfg.runtime.policy == "development"
    assert cfg.stt.sample_rate == 16000 and cfg.tts.voice == "af_heart"
    assert cfg.agent.barge_in is True


def test_precedence_file_then_env_then_overrides(tmp_path):
    p = _write(tmp_path, 'config_version = 2\n[stt]\nmodel = "small"\nvad_threshold = 0.6\n'
                         '[tts]\nspeed = 1.2\n')
    cfg = load_config(p, env={"OPENVOX_STT_MODEL": "tiny", "OPENVOX_TTS_SPEED": "1.5"},
                      overrides={"tts": {"speed": 0.9}})
    assert cfg.stt.model == "tiny"            # env beats file
    assert cfg.stt.vad_threshold == 0.6       # file beats default
    assert cfg.tts.speed == 0.9               # override beats env


def test_env_coercion_for_bool_and_optional():
    cfg = load_config(env={"OPENVOX_AGENT_BARGE_IN": "off", "OPENVOX_AGENT_GREETING": "none",
                           "OPENVOX_AUDIO_INPUT_DEVICE": "3"})
    assert cfg.agent.barge_in is False and cfg.agent.greeting is None
    assert cfg.audio.input_device == "3"


@pytest.mark.parametrize("text, match", [
    ('config_version = 2\n[sttt]\nmodel = "x"\n', "unknown config section"),
    ('config_version = 2\n[stt]\nmodle = "x"\n', "unknown key stt.modle"),
    ('config_version = 2\n[tts]\nspeed = "fast"\n', "tts.speed"),
    ('config_version = 2\n[tts]\nspeed = 9.0\n', r"\[tts\] speed"),
    ('config_version = 2\n[agent]\nbarge_in = 1\n', "agent.barge_in"),
    ('config_version = 2\n[audio]\ncapture_rate = 12345\n', "capture_rate"),
    ('config_version = 2\n[audio]\naec = "speex"\n', "aec must be"),
    ('config_version = 2\n[audio]\naec = "webrtc"\ncapture_rate = 44100\n', "needs capture_rate"),
    ('config_version = 2\n[audio]\naec = "numpy"\nnoise_suppression = true\n', "need aec"),
    ('config_version = 2\n[enhance]\nsolver = "magic"\n', "solver"),
    ('config_version = 2\n[enroll]\nquality = "ultra"\n', r"\[enroll\]"),
    ('config_version = 9\n', "unsupported config_version"),
    ('config_version = 2\n[runtime]\npolicy = "sovereign"\n', "allow_download"),
    ('not toml [', "invalid TOML"),
])
def test_invalid_configs_are_rejected(tmp_path, text, match):
    with pytest.raises(ConfigError, match=match):
        load_config(_write(tmp_path, text), env={})


def test_sovereign_with_downloads_disabled_is_valid(tmp_path):
    p = _write(tmp_path, 'config_version = 2\n[runtime]\npolicy = "sovereign"\n'
                         '[models]\nallow_download = false\n')
    assert load_config(p, env={}).runtime.policy == "sovereign"


def test_legacy_stt_only_file_is_migrated_with_a_warning(tmp_path):
    p = _write(tmp_path, 'model = "tiny"\nlanguage = "en"\n')
    with pytest.warns(DeprecationWarning, match="legacy STT-only"):
        cfg = load_config(p, env={})
    assert cfg.stt.model == "tiny"


def test_printed_default_config_round_trips(tmp_path):
    p = _write(tmp_path, to_toml(OpenVoxConfig()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_config(p, env={}).as_dict() == OpenVoxConfig().as_dict()


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
