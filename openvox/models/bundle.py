"""Signed offline deployment bundles (.ovxbundle) with Ed25519 verification."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass

from openvox.core.audit import AuditLog, default_audit_log
from openvox.core.errors import ModelIntegrityError, PolicyError
from openvox.core.policy import is_sovereign
from openvox.models.manifest import ModelManifest
from openvox.models.store import InstalledModel, ModelStore, sha256_file

BUNDLE_FORMAT = "openvox.bundle"
BUNDLE_VERSION = 1

# ------------------------------------------------------------------ Ed25519 (RFC 8032)
# Uses `cryptography` when installed, with a self-contained RFC 8032 Ed25519
# implementation as fallback so air-gapped signing/verification always works.

_Q = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _Q - 2, _Q)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)


def _ed_xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _Q - 2, _Q) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = (x * _I) % _Q
    if x % 2 != 0:
        x = _Q - x
    return x


_BY = (4 * pow(5, _Q - 2, _Q)) % _Q
_BX = _ed_xrecover(_BY)
_B = (_BX % _Q, _BY % _Q, 1, (_BX * _BY) % _Q)


def _ed_add(p, q):
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _Q
    b = ((y1 + x1) * (y2 + x2)) % _Q
    c = (2 * t1 * t2 * _D) % _Q
    d = (2 * z1 * z2) % _Q
    e = (b - a) % _Q
    f = (d - c) % _Q
    g = (d + c) % _Q
    h = (b + a) % _Q
    return ((e * f) % _Q, (g * h) % _Q, (f * g) % _Q, (e * h) % _Q)


def _ed_scalarmult(p, e: int):
    res = (0, 1, 1, 0)
    cur = p
    while e > 0:
        if e & 1:
            res = _ed_add(res, cur)
        cur = _ed_add(cur, cur)
        e >>= 1
    return res


def _ed_encodepoint(p) -> bytes:
    x, y, z, _ = p
    zi = pow(z, _Q - 2, _Q)
    x = (x * zi) % _Q
    y = (y * zi) % _Q
    bits = y | ((x & 1) << 255)
    return bits.to_bytes(32, "little")


def _ed_decodepoint(s: bytes):
    if len(s) != 32:
        raise ValueError("invalid Ed25519 point length")
    y = int.from_bytes(s, "little")
    x_sign = (y >> 255) & 1
    y &= (1 << 255) - 1
    if y >= _Q:
        raise ValueError("invalid Ed25519 y coordinate")
    x = _ed_xrecover(y)
    if (x & 1) != x_sign:
        x = _Q - x
    p = (x, y, 1, (x * y) % _Q)
    if (-x * x + y * y - 1 - _D * x * x * y * y) % _Q != 0:
        raise ValueError("point not on Ed25519 curve")
    return p


def _ed_publickey_pure(sk: bytes) -> bytes:
    h = hashlib.sha512(sk).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return _ed_encodepoint(_ed_scalarmult(_B, a))


def _ed_sign_pure(msg: bytes, sk: bytes) -> bytes:
    h = hashlib.sha512(sk).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    pk = _ed_encodepoint(_ed_scalarmult(_B, a))
    r = int.from_bytes(hashlib.sha512(h[32:] + msg).digest(), "little") % _L
    rp = _ed_encodepoint(_ed_scalarmult(_B, r))
    k = int.from_bytes(hashlib.sha512(rp + pk + msg).digest(), "little") % _L
    s = (r + k * a) % _L
    return rp + s.to_bytes(32, "little")


def _ed_verify_pure(msg: bytes, sig: bytes, pk: bytes) -> bool:
    if len(sig) != 64 or len(pk) != 32:
        return False
    try:
        r_pt = _ed_decodepoint(sig[:32])
        a_pt = _ed_decodepoint(pk)
    except ValueError:
        return False
    s = int.from_bytes(sig[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + pk + msg).digest(), "little") % _L
    lhs = _ed_scalarmult(_B, s)
    rhs = _ed_add(r_pt, _ed_scalarmult(a_pt, k))
    return _ed_encodepoint(lhs) == _ed_encodepoint(rhs)


def _decode_key(key: str | bytes) -> bytes:
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        if len(raw) == 32:
            return raw
        key_str = raw.decode("utf-8").strip()
    else:
        key_str = str(key).strip()
        if os.path.isfile(key_str):
            with open(key_str, "r", encoding="utf-8") as fh:
                key_str = fh.read().strip()
    if len(key_str) == 64:
        try:
            return bytes.fromhex(key_str)
        except ValueError:
            pass
    raw = base64.b64decode(key_str)
    if len(raw) != 32:
        raise ValueError(f"Ed25519 key must be 32 raw bytes, got {len(raw)}")
    return raw


def generate_keypair() -> tuple[str, str]:
    """Return ``(private_key_b64, public_key_b64)`` for bundle signing."""
    sk = os.urandom(32)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        pk = Ed25519PrivateKey.from_private_bytes(sk).public_key().public_bytes(
            Encoding.Raw, PublicFormat.Raw
        )
    except ImportError:
        pk = _ed_publickey_pure(sk)
    return base64.b64encode(sk).decode("ascii"), base64.b64encode(pk).decode("ascii")


def _sign_bytes(data: bytes, private_key: str | bytes) -> bytes:
    sk = _decode_key(private_key)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        return Ed25519PrivateKey.from_private_bytes(sk).sign(data)
    except ImportError:
        return _ed_sign_pure(data, sk)


def _verify_bytes(data: bytes, sig: bytes, public_key: str | bytes) -> bool:
    pk = _decode_key(public_key)
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        Ed25519PublicKey.from_public_bytes(pk).verify(sig, data)
        return True
    except ImportError:
        return _ed_verify_pure(data, sig, pk)
    except Exception:
        return False


# ------------------------------------------------------------------ bundle API

@dataclass(frozen=True)
class BundleVerifyResult:
    signed: bool
    models: list[tuple[str, str]]
    # the verified manifests, in ``models`` order: install uses these rather
    # than re-reading the archive (which could have changed since)
    manifests: tuple = ()


def create_bundle(store: ModelStore, model_specs: list[str], out_path: str | os.PathLike, *,
                  private_key: str | bytes | None = None) -> str:
    """Package installed models from ``store`` into an ``.ovxbundle`` archive."""
    if not model_specs:
        raise ValueError("specify at least one model_id[@version] to bundle")
    resolved: list[InstalledModel] = []
    for spec in model_specs:
        mid, _, ver = spec.partition("@")
        inst = store.resolve(mid, ver or None)
        store.verify(inst.manifest.model_id, inst.manifest.version, full_hash=True)
        resolved.append(inst)

    entries = []
    dest = os.path.abspath(os.fspath(out_path))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dest) + ".", suffix=".tmp",
                               dir=os.path.dirname(dest) or ".")
    try:
        with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as zf:
            for inst in resolved:
                m = inst.manifest
                prefix = f"models/{m.model_id}/{m.version}"
                manifest_bytes = json.dumps(m.to_dict(), indent=2, sort_keys=True).encode("utf-8")
                m_arc = f"{prefix}/manifest.json"
                zf.writestr(m_arc, manifest_bytes)
                entries.append({
                    "model_id": m.model_id,
                    "version": m.version,
                    "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "files": [f.to_dict() for f in m.files],
                })
                for mf in m.files:
                    src = os.path.join(inst.path, mf.path)
                    zf.write(src, f"{prefix}/{mf.path}")

            bundle_manifest = {
                "format": BUNDLE_FORMAT,
                "version": BUNDLE_VERSION,
                "created_at": time.time(),
                "models": entries,
            }
            bm_bytes = json.dumps(bundle_manifest, indent=2, sort_keys=True).encode("utf-8")
            zf.writestr("bundle_manifest.json", bm_bytes)
            if private_key is not None:
                sig = _sign_bytes(bm_bytes, private_key)
                zf.writestr("bundle_manifest.sig", base64.b64encode(sig).decode("ascii"))
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return dest


def verify_bundle(bundle_path: str | os.PathLike, *,
                  trusted_keys: list[str | bytes] | None = None,
                  sovereign: bool | None = None) -> BundleVerifyResult:
    """Verify bundle structure, optional Ed25519 signature, and member digests."""
    p = os.fspath(bundle_path)
    sov = is_sovereign(sovereign)
    try:
        with zipfile.ZipFile(p, "r") as zf:
            names = set(zf.namelist())
            if "bundle_manifest.json" not in names:
                raise ModelIntegrityError(f"{p}: missing bundle_manifest.json")
            bm_bytes = zf.read("bundle_manifest.json")
            bm = json.loads(bm_bytes.decode("utf-8"))
            if bm.get("format") != BUNDLE_FORMAT or bm.get("version") != BUNDLE_VERSION:
                raise ModelIntegrityError(f"{p}: invalid bundle format/version")

            has_sig = "bundle_manifest.sig" in names
            if sov and not has_sig:
                raise PolicyError(f"{p}: sovereign policy rejects unsigned bundle")
            if trusted_keys and not has_sig:
                # a caller that names trusted keys expects a signature: an
                # unsigned bundle here is most likely a stripped one
                raise ModelIntegrityError(f"{p}: bundle is unsigned but trusted keys were given")
            if has_sig:
                if not trusted_keys:
                    if sov:
                        raise PolicyError(f"{p}: sovereign policy requires a trusted key to verify bundle")
                else:
                    sig_raw = base64.b64decode(zf.read("bundle_manifest.sig").decode("ascii").strip())
                    if not any(_verify_bytes(bm_bytes, sig_raw, k) for k in trusted_keys):
                        raise ModelIntegrityError(f"{p}: bundle signature verification failed")

            models_out: list[tuple[str, str]] = []
            manifests_out: list[ModelManifest] = []
            for entry in bm.get("models", []):
                mid = str(entry["model_id"])
                ver = str(entry["version"])
                prefix = f"models/{mid}/{ver}"
                m_bytes = zf.read(f"{prefix}/manifest.json")
                if hashlib.sha256(m_bytes).hexdigest() != entry["manifest_sha256"]:
                    raise ModelIntegrityError(f"{p}: manifest digest mismatch for {mid}@{ver}")
                manifest = ModelManifest.from_dict(json.loads(m_bytes.decode("utf-8")))
                try:
                    manifest.validate()          # rejects '..', separators, absolute paths
                except Exception as exc:
                    raise ModelIntegrityError(f"{p}: invalid manifest for {mid}@{ver}: {exc}") from exc
                if (manifest.model_id, manifest.version) != (mid, ver):
                    raise ModelIntegrityError(f"{p}: entry {mid}@{ver} holds a manifest for "
                                              f"{manifest.model_id}@{manifest.version}")
                for mf in manifest.files:
                    arc = f"{prefix}/{mf.path}"
                    if arc not in names:
                        raise ModelIntegrityError(f"{p}: missing file {arc}")
                    h = hashlib.sha256()
                    total = 0
                    with zf.open(arc) as fh:
                        while True:
                            chunk = fh.read(1 << 20)
                            if not chunk:
                                break
                            total += len(chunk)
                            h.update(chunk)
                    if mf.size and total != mf.size:
                        raise ModelIntegrityError(f"{p}: {arc} size {total} != {mf.size}")
                    if mf.sha256 and h.hexdigest() != mf.sha256.lower():
                        raise ModelIntegrityError(f"{p}: {arc} sha256 mismatch")
                models_out.append((mid, ver))
                manifests_out.append(manifest)
            return BundleVerifyResult(signed=has_sig, models=models_out,
                                      manifests=tuple(manifests_out))
    except zipfile.BadZipFile as exc:
        raise ModelIntegrityError(f"{p}: corrupt bundle archive ({exc})") from exc


def install_bundle(store: ModelStore, bundle_path: str | os.PathLike, *,
                   trusted_keys: list[str | bytes] | None = None,
                   sovereign: bool | None = None,
                   pin: bool = True,
                   audit: AuditLog | None = None) -> list[InstalledModel]:
    """Verify and install every model from ``bundle_path`` into ``store``."""
    alog = audit if audit is not None else default_audit_log()
    p = os.fspath(bundle_path)
    try:
        res = verify_bundle(p, trusted_keys=trusted_keys, sovereign=sovereign)
    except BaseException as exc:
        alog.record("bundle.install", outcome="error", bundle=os.path.basename(p), error=type(exc).__name__)
        raise

    installed: list[InstalledModel] = []
    tmpdir = os.path.realpath(tempfile.mkdtemp(prefix="ovxbundle-"))
    try:
        with zipfile.ZipFile(p, "r") as zf:
            for i, manifest in enumerate(res.manifests):
                mid, ver = manifest.model_id, manifest.version
                prefix = f"models/{mid}/{ver}/"
                src_dir = os.path.join(tmpdir, str(i))
                # Extract exactly the files the verified manifest lists; any
                # other member (including '../' names) is never written.
                # store.install re-hashes every file against this manifest.
                for mf in manifest.files:
                    dst = os.path.realpath(os.path.join(src_dir, mf.path))
                    if os.path.commonpath([dst, tmpdir]) != tmpdir:
                        raise ModelIntegrityError(f"{p}: unsafe path {mf.path!r} in {mid}@{ver}")
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with zf.open(prefix + mf.path) as src_fh, open(dst, "wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh, 1 << 20)
                installed.append(store.install(manifest, source_dir=src_dir, pin=pin))
        alog.record("bundle.install", bundle=os.path.basename(p),
                    signed=res.signed, models=[f"{m.manifest.model_id}@{m.manifest.version}" for m in installed])
        return installed
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
