"""OVX v2: profiles load without unpickling and reject tampering."""
import json
import pickle
import types
import zipfile

import numpy as np
import pytest

pytest.importorskip("safetensors")

import openvox.enroll.profile as prof_mod
from openvox.enroll.profile import ProfileFormatError, VoiceProfile


def _conds():
    t3 = types.SimpleNamespace(
        speaker_emb=np.arange(8, dtype=np.float32).reshape(1, 8),
        clap_emb=None,
        cond_prompt_speech_tokens=np.array([[1, 2, 3]], dtype=np.int64),
        emotion_adv=np.full((1, 1, 1), 0.5, dtype=np.float32),
    )
    gen = {"prompt_token": np.array([[4, 5]], dtype=np.int64),
           "prompt_feat": np.ones((1, 3, 2), dtype=np.float32),
           "embedding": None}
    return types.SimpleNamespace(t3=t3, gen=gen)


@pytest.fixture
def no_torch_rebuild(monkeypatch):
    # return the plain fields instead of building Chatterbox objects
    monkeypatch.setattr(prof_mod, "_fields_to_conditionals", lambda fields: fields)


def test_roundtrip_preserves_fields(tmp_path, no_torch_rebuild):
    path = tmp_path / "alice.ovx"
    VoiceProfile(_conds(), 0.91, {"stage": "B", "clip_sha1": ["ab", None]}).save(str(path))
    loaded = VoiceProfile.load(str(path))
    assert loaded.score == pytest.approx(0.91)
    assert loaded.metadata == {"stage": "B", "clip_sha1": ["ab", None]}
    f = loaded.conditionals
    np.testing.assert_array_equal(f["t3"]["speaker_emb"], np.arange(8, dtype=np.float32).reshape(1, 8))
    assert f["t3"]["clap_emb"] is None and f["gen"]["embedding"] is None
    assert f["gen"]["prompt_token"].dtype == np.int64


def test_file_is_a_zip_with_only_manifest_and_tensors(tmp_path):
    path = tmp_path / "a.ovx"
    VoiceProfile(_conds(), 0.5, {}).save(str(path))
    with zipfile.ZipFile(path) as zf:
        assert sorted(zf.namelist()) == ["manifest.json", "tensors.safetensors"]
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["format"] == "openvox.voice-profile" and manifest["schema"] == 2


def test_tampered_tensors_are_rejected(tmp_path, no_torch_rebuild):
    path = tmp_path / "a.ovx"
    VoiceProfile(_conds(), 0.5, {}).save(str(path))
    with zipfile.ZipFile(path) as zf:
        manifest, blob = zf.read("manifest.json"), bytearray(zf.read("tensors.safetensors"))
    blob[-1] ^= 0xFF
    bad = tmp_path / "bad.ovx"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("manifest.json", manifest)
        zf.writestr("tensors.safetensors", bytes(blob))
    with pytest.raises(ProfileFormatError, match="checksum"):
        VoiceProfile.load(str(bad))


def test_extra_archive_entries_are_rejected(tmp_path, no_torch_rebuild):
    path = tmp_path / "a.ovx"
    VoiceProfile(_conds(), 0.5, {}).save(str(path))
    with zipfile.ZipFile(path, "a") as zf:
        zf.writestr("payload.pkl", b"x")
    with pytest.raises(ProfileFormatError, match="unexpected entries"):
        VoiceProfile.load(str(path))


class _Evil:
    def __reduce__(self):
        return (exec, ("import builtins; builtins.OPENVOX_PWNED = True",))


def test_legacy_pickle_is_refused_by_default(tmp_path):
    import builtins
    path = tmp_path / "old.ovx"
    path.write_bytes(pickle.dumps({"schema": 1, "conditionals": _Evil(), "score": 0, "metadata": {}},
                                  protocol=2))
    with pytest.raises(ProfileFormatError, match="legacy"):
        VoiceProfile.load(str(path))
    assert not hasattr(builtins, "OPENVOX_PWNED")


def test_torch_zip_style_legacy_file_is_identified(tmp_path):
    path = tmp_path / "old_zip.ovx"
    with zipfile.ZipFile(path, "w") as zf:            # the layout torch.save writes
        zf.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
        zf.writestr("archive/version", b"3\n")
    with pytest.raises(ProfileFormatError, match="legacy"):
        VoiceProfile.load(str(path))


def test_unknown_file_is_rejected(tmp_path):
    path = tmp_path / "junk.ovx"
    path.write_bytes(b"not a profile")
    with pytest.raises(ProfileFormatError, match="not an OpenVox"):
        VoiceProfile.load(str(path))


def test_non_json_metadata_is_rejected_at_save(tmp_path):
    with pytest.raises(TypeError, match="JSON"):
        VoiceProfile(_conds(), 0.5, {"bad": object()}).save(str(tmp_path / "x.ovx"))
    assert not list(tmp_path.iterdir())               # no partial file left behind
