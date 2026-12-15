import threading
import time

import pytest

from openvox.core.errors import ModelIntegrityError, ModelNotProvisioned, PolicyError
from openvox.models.bundle import create_bundle, generate_keypair, install_bundle, verify_bundle
from openvox.models.manager import ModelManager
from openvox.models.manifest import ModelFile, ModelManifest, get_builtin_manifest, list_builtin_manifests
from openvox.models.store import ModelStore


def _make_source(tmp_path, name="weights.bin", content=b"openvox-model-v1"):
    src = tmp_path / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / name).write_bytes(content)
    return src


def test_builtin_manifests_catalog():
    items = list_builtin_manifests()
    assert len(items) >= 8
    assert get_builtin_manifest("openvox.tts.kokoro.v1_0") is not None


def test_store_install_verify_pin_rollback_and_tamper(tmp_path):
    store = ModelStore(tmp_path / "store")
    m1 = ModelManifest(model_id="test.stt", version="1.0", task="speech_to_text",
                       backend="fake", files=(ModelFile("weights.bin"),))
    m2 = ModelManifest(model_id="test.stt", version="2.0", task="speech_to_text",
                       backend="fake", files=(ModelFile("weights.bin"),))
    store.install(m1, source_dir=_make_source(tmp_path / "s1", content=b"v1-weights"), pin=True)
    store.install(m2, source_dir=_make_source(tmp_path / "s2", content=b"v2-weights"), pin=True)

    assert store.resolve("test.stt").manifest.version == "2.0"
    assert store.verify("test.stt").ok
    assert store.rollback("test.stt").manifest.version == "1.0"

    # Tamper a byte -> detected by verify
    wpath = tmp_path / "store" / "test.stt" / "1.0" / "weights.bin"
    wpath.write_bytes(b"v1-tamperd")
    with pytest.raises(ModelIntegrityError):
        store.verify("test.stt", "1.0")


def test_store_sovereign_forbids_download(tmp_path):
    store = ModelStore(tmp_path / "store", sovereign=True)
    m = ModelManifest(model_id="test.dl", version="1.0", task="tts", backend="fake",
                      files=(ModelFile("a.bin", url="https://example.com/a.bin"),))
    with pytest.raises(PolicyError):
        store.install(m)
    with pytest.raises(ModelNotProvisioned):
        store.resolve("missing.model")


def test_signed_bundle_roundtrip_and_sovereign_checks(tmp_path):
    src_store = ModelStore(tmp_path / "src_store")
    m = ModelManifest(model_id="test.bundle.model", version="1.0", task="tts", backend="fake",
                      files=(ModelFile("model.bin"),))
    src_store.install(m, source_dir=_make_source(tmp_path, name="model.bin", content=b"payload-123"))

    sk, pk = generate_keypair()
    _, wrong_pk = generate_keypair()

    signed_bundle = tmp_path / "site.ovxbundle"
    unsigned_bundle = tmp_path / "unsigned.ovxbundle"
    create_bundle(src_store, ["test.bundle.model@1.0"], signed_bundle, private_key=sk)
    create_bundle(src_store, ["test.bundle.model@1.0"], unsigned_bundle, private_key=None)

    assert verify_bundle(signed_bundle, trusted_keys=[pk], sovereign=True).signed is True
    with pytest.raises(ModelIntegrityError, match="signature"):
        verify_bundle(signed_bundle, trusted_keys=[wrong_pk], sovereign=True)
    with pytest.raises(PolicyError, match="unsigned"):
        verify_bundle(unsigned_bundle, trusted_keys=[pk], sovereign=True)

    dst_store = ModelStore(tmp_path / "dst_store", sovereign=True)
    installed = install_bundle(dst_store, signed_bundle, trusted_keys=[pk], sovereign=True)
    assert len(installed) == 1
    assert dst_store.verify("test.bundle.model", "1.0").ok


def test_model_manager_lru_eviction_and_serialized_queue(tmp_path):
    store = ModelStore(tmp_path / "store")
    for mid in ("m.a", "m.b", "m.c"):
        m = ModelManifest(model_id=mid, version="1.0", task="clone", backend="fake",
                          estimated_mb=60, files=(ModelFile("w.bin"),))
        store.install(m, source_dir=_make_source(tmp_path / mid, name="w.bin", content=mid.encode()))

    class _Stateful:
        def __init__(self, mid):
            self.mid = mid
            self.active = None

        def run(self, val):
            assert self.active is None
            self.active = val
            time.sleep(0.01)
            out = f"{self.mid}:{val}"
            self.active = None
            return out

    mgr = ModelManager(store=store, max_memory_mb=130)
    ha = mgr.acquire("m.a", device="cpu", loader=lambda d, p: _Stateful("m.a"))
    # Concurrent calls on same handle must serialize cleanly
    results = {}
    def worker(i):
        results[i] = ha.infer(lambda m, x: m.run(x), i)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert results == {i: f"m.a:{i}" for i in range(6)}
    ha.release()  # refcount -> 0

    # Acquiring m.b (60+60=120 <= 130) keeps m.a; acquiring m.c (180 > 130) evicts m.a (LRU)
    hb = mgr.acquire("m.b", device="cpu", residency="pinned", loader=lambda d, p: _Stateful("m.b"))
    hb.release()
    hc = mgr.acquire("m.c", device="cpu", loader=lambda d, p: _Stateful("m.c"))
    hc.release()
    health = mgr.health()
    resident_ids = [r["model_id"] for r in health["resident"]]
    assert "m.a" not in resident_ids
    assert "m.b" in resident_ids and "m.c" in resident_ids
    assert health["evictions"] >= 1
    mgr.close()


def _one_model_store(tmp_path):
    from openvox.core.audit import AuditLog
    from openvox.models.manifest import ModelFile
    src = tmp_path / "src"
    src.mkdir()
    (src / "w.bin").write_bytes(b"weights")
    store = ModelStore(tmp_path / "store", audit=AuditLog(str(tmp_path / "audit.jsonl")))
    store.install(ModelManifest(model_id="tiny", version="1", task="speech_to_text", backend="fake",
                                files=(ModelFile(path="w.bin"),)), source_dir=src)
    return store


def test_bundle_member_with_dotdot_is_never_written(tmp_path):
    """Zip slip: an entry appended to a signed bundle must not escape."""
    import zipfile
    store = _one_model_store(tmp_path)
    sk, pk = generate_keypair()
    b = create_bundle(store, ["tiny@1"], tmp_path / "b.ovxbundle", private_key=sk)
    with zipfile.ZipFile(b, "a") as zf:
        zf.writestr("models/tiny/1/" + "../" * 30 + "escaped.txt", b"x")
        zf.writestr("models/tiny/1/extra.bin", b"not in the manifest")
    target = tmp_path.anchor and __import__("pathlib").Path(tmp_path.anchor) / "escaped.txt"
    existed = target.exists()
    out = install_bundle(store, b, trusted_keys=[pk])
    assert target.exists() == existed
    assert not (__import__("pathlib").Path(out[0].path) / "extra.bin").exists()


def test_stripped_signature_is_rejected_when_keys_are_given(tmp_path):
    import zipfile
    from openvox.core.errors import ModelIntegrityError
    store = _one_model_store(tmp_path)
    sk, pk = generate_keypair()
    b = create_bundle(store, ["tiny@1"], tmp_path / "b.ovxbundle", private_key=sk)
    stripped = tmp_path / "stripped.ovxbundle"
    with zipfile.ZipFile(b) as zin, zipfile.ZipFile(stripped, "w") as zout:
        for n in zin.namelist():
            if n != "bundle_manifest.sig":
                zout.writestr(n, zin.read(n))
    with pytest.raises(ModelIntegrityError, match="unsigned"):
        verify_bundle(stripped, trusted_keys=[pk], sovereign=False)


def test_pure_python_and_cryptography_ed25519_agree():
    """Bundles signed on a machine without `cryptography` verify on one with
    it, and the reverse (Ed25519 is deterministic: identical signatures)."""
    pytest.importorskip("cryptography")
    import os
    from openvox.models import bundle as b
    sk = os.urandom(32)
    msg = b"openvox bundle manifest"
    pk = b._ed_publickey_pure(sk)
    sig_pure = b._ed_sign_pure(msg, sk)
    sig_lib = b._sign_bytes(msg, sk)
    assert sig_pure == sig_lib
    assert b._verify_bytes(msg, sig_pure, pk) and b._ed_verify_pure(msg, sig_lib, pk)
    assert not b._verify_bytes(msg + b"!", sig_pure, pk)
