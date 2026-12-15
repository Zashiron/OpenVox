import pickle
import types

import numpy as np
import pytest

pytest.importorskip("safetensors")

import openvox.enroll.profile as prof_mod
from openvox.core.errors import PolicyError, ProfileFormatError
from openvox.enroll.profile import VoiceProfile
from openvox.models.bundle import generate_keypair
from openvox.profiles.manager import ProfileManager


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


def test_v3_profile_metadata_signature_and_compat(tmp_path, monkeypatch):
    monkeypatch.setattr(prof_mod, "_fields_to_conditionals", lambda fields: fields)
    sk, pk = generate_keypair()
    _, wrong_pk = generate_keypair()
    path = tmp_path / "alice_v3.ovx"

    VoiceProfile(_conds(), 0.93, {"stage": "B"}).save(
        str(path),
        schema=3,
        profile_id="prof-alice-1",
        model_compat={"model_id": "openvox.clone.chatterbox.v1", "version": "1.0"},
        consent={"subject": "Alice", "obtained_by": "lab", "date": "2026-12-15", "scope": "internal"},
        signing_key=sk,
    )
    info = VoiceProfile.inspect(str(path))
    assert info["schema"] == 3
    assert info["profile_id"] == "prof-alice-1"
    assert info["consent"]["subject"] == "Alice"

    loaded = VoiceProfile.load(
        str(path), trusted_keys=[pk],
        expected_model={"model_id": "openvox.clone.chatterbox.v1", "version": "1.0"},
    )
    assert loaded.score == pytest.approx(0.93)

    with pytest.raises(ProfileFormatError, match="signature"):
        VoiceProfile.load(str(path), trusted_keys=[wrong_pk])

    monkeypatch.setenv("OPENVOX_RUNTIME_POLICY", "sovereign")
    with pytest.raises(ProfileFormatError, match="built for"):
        VoiceProfile.load(str(path), expected_model={"model_id": "other.model", "version": "2.0"})


def test_sovereign_forbids_legacy_pickle_even_with_trust_legacy(tmp_path, monkeypatch):
    path = tmp_path / "legacy.ovx"
    path.write_bytes(pickle.dumps({"schema": 1, "conditionals": {}, "score": 0.5, "metadata": {}}, protocol=2))
    monkeypatch.setenv("OPENVOX_RUNTIME_POLICY", "sovereign")
    with pytest.raises(PolicyError, match="legacy"):
        VoiceProfile.load(str(path), trust_legacy=True)


def test_profile_manager_crud_and_secure_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(prof_mod, "_fields_to_conditionals", lambda fields: fields)
    src = tmp_path / "alice.ovx"
    VoiceProfile(_conds(), 0.88, {}).save(
        str(src), schema=3, profile_id="alice-id-123",
        consent={"subject": "Alice", "scope": "test"},
    )
    pm = ProfileManager(tmp_path / "managed")
    entry = pm.import_profile(src, name="alice")
    assert entry.profile_id == "alice-id-123"
    assert entry.has_consent is True
    assert pm.resolve("alice") == entry.path
    assert pm.resolve("alice-id-123") == entry.path
    assert len(pm.list()) == 1

    exported = tmp_path / "exported.ovx"
    pm.export_profile("alice", exported)
    assert exported.is_file()

    assert pm.delete("alice-id-123") is True
    assert pm.list() == []


def test_stripped_profile_signature_is_rejected(tmp_path, monkeypatch):
    import zipfile
    monkeypatch.setattr(prof_mod, "_fields_to_conditionals", lambda fields: fields)
    sk, pk = generate_keypair()
    path = tmp_path / "signed.ovx"
    VoiceProfile(_conds(), 0.9, {}).save(str(path), schema=3, signing_key=sk)
    stripped = tmp_path / "stripped.ovx"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(stripped, "w") as zout:
        for n in zin.namelist():
            if n != "manifest.sig":
                zout.writestr(n, zin.read(n))
    VoiceProfile.load(str(stripped))                       # no keys: integrity checks only
    with pytest.raises(ProfileFormatError, match="unsigned"):
        VoiceProfile.load(str(stripped), trusted_keys=[pk])
