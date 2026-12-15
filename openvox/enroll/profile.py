"""Voice profiles (``.ovx``).

Format v2 (current) is a zip container holding

* ``manifest.json``        - format id, schema, score, metadata, field layout,
                             SHA-256 of the tensor blob;
* ``tensors.safetensors``  - the conditioning tensors.

Nothing in a v2 file is unpickled, so opening a profile from an untrusted
source cannot execute code. Every part is size-limited and validated.

Format v1 (legacy) was a ``torch.save`` pickle. Loading it requires
``trust_legacy=True`` because unpickling can run arbitrary code; convert your
own v1 files once with :meth:`VoiceProfile.migrate`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openvox._paths import secure_chmod
from openvox.core.policy import is_sovereign, require_legacy_profile_allowed

log = logging.getLogger(__name__)

FORMAT_ID = "openvox.voice-profile"
_MANIFEST = "manifest.json"
_TENSORS = "tensors.safetensors"
_SIGNATURE = "manifest.sig"
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_TENSOR_BYTES = 48 * 1024 * 1024
MAX_FIELDS = 64
_GROUPS = ("t3", "gen")
_ALLOWED_DTYPES = {"float16", "float32", "float64", "int8", "int16", "int32",
                   "int64", "uint8", "bool"}


from openvox.core.errors import ProfileFormatError  # noqa: E402  (re-exported)


def _encrypt_blob(blob: bytes, key: bytes, key_id: str) -> tuple[bytes, dict]:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise ProfileFormatError(
            'Encrypted voice profiles require cryptography: pip install "openvox[security]"'
        ) from exc
    if len(key) not in (16, 24, 32):
        raise ValueError("encryption_key must be 16, 24, or 32 bytes")
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, blob, FORMAT_ID.encode("ascii"))
    return ct, {"algorithm": "aes-gcm", "key_id": key_id,
                "nonce": base64.b64encode(nonce).decode("ascii")}


def _decrypt_blob(ct: bytes, enc_meta: dict, key: bytes | None) -> bytes:
    if key is None:
        raise ProfileFormatError("profile tensors are encrypted; pass decryption_key")
    if enc_meta.get("algorithm") != "aes-gcm":
        raise ProfileFormatError(f"unsupported encryption algorithm: {enc_meta.get('algorithm')!r}")
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise ProfileFormatError(
            'Encrypted voice profiles require cryptography: pip install "openvox[security]"'
        ) from exc
    nonce = base64.b64decode(enc_meta["nonce"])
    try:
        return AESGCM(key).decrypt(nonce, ct, FORMAT_ID.encode("ascii"))
    except Exception as exc:
        raise ProfileFormatError(f"failed to decrypt profile tensors: {exc}") from exc


@dataclass
class VoiceProfile:
    SCHEMA_VERSION = 2
    V3_SCHEMA_VERSION = 3
    LEGACY_SCHEMA_VERSION = 1

    conditionals: Any  # Chatterbox Conditionals (opaque here)
    score: float
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ save
    def save(self, path: str, *, schema: int | None = None,
             profile_id: str | None = None,
             created_at: float | None = None,
             model_compat: dict[str, str] | None = None,
             consent: dict[str, Any] | None = None,
             encryption_key: bytes | None = None,
             key_id: str = "default",
             signing_key: str | bytes | None = None) -> None:
        """Write a v2 (default) or v3 profile atomically with owner-only permissions."""
        from safetensors.numpy import save as st_save

        v3_requested = any(x is not None for x in (profile_id, created_at, model_compat,
                                                   consent, encryption_key, signing_key))
        target_schema = schema if schema is not None else (
            self.V3_SCHEMA_VERSION if v3_requested else self.SCHEMA_VERSION
        )
        if target_schema not in (self.SCHEMA_VERSION, self.V3_SCHEMA_VERSION):
            raise ValueError(f"unsupported profile schema {target_schema!r}")

        fields = _conditionals_to_fields(self.conditionals)
        tensors: dict[str, np.ndarray] = {}
        layout: dict[str, dict] = {}
        for group in _GROUPS:
            for name, value in fields.get(group, {}).items():
                key = f"{group}.{name}"
                if value is None:
                    layout[key] = {"kind": "none"}
                elif isinstance(value, (bool, int, float)):
                    layout[key] = {"kind": "scalar", "value": value}
                elif isinstance(value, np.ndarray):
                    if value.dtype.name not in _ALLOWED_DTYPES:
                        raise TypeError(f"profile field {key} has unsupported dtype {value.dtype}")
                    tensors[key] = np.ascontiguousarray(value)
                    layout[key] = {"kind": "tensor"}
                else:
                    raise TypeError(f"profile field {key} has unsupported type {type(value).__name__}")
        raw_blob = st_save(tensors) if tensors else b""
        blob = raw_blob
        enc_meta = None
        if encryption_key is not None:
            if target_schema < self.V3_SCHEMA_VERSION:
                target_schema = self.V3_SCHEMA_VERSION
            blob, enc_meta = _encrypt_blob(raw_blob, encryption_key, key_id)

        manifest: dict[str, Any] = {
            "format": FORMAT_ID,
            "schema": target_schema,
            "score": float(self.score),
            "metadata": self.metadata,
            "fields": layout,
            "tensors_sha256": hashlib.sha256(blob).hexdigest(),
        }
        if target_schema >= self.V3_SCHEMA_VERSION:
            manifest["profile_id"] = profile_id or str(self.metadata.get("profile_id") or uuid.uuid4())
            manifest["created_at"] = float(created_at if created_at is not None else time.time())
            if model_compat is not None:
                manifest["model_compat"] = dict(model_compat)
            if consent is not None:
                manifest["consent"] = dict(consent)
            if enc_meta is not None:
                manifest["encryption"] = enc_meta

        try:
            manifest_bytes = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise TypeError(f"profile metadata must be JSON-serializable: {exc}") from exc

        sig_bytes = None
        if signing_key is not None:
            from openvox.models.bundle import _sign_bytes
            sig = _sign_bytes(manifest_bytes + b"\n" + hashlib.sha256(blob).digest(), signing_key)
            sig_bytes = base64.b64encode(sig).decode("ascii")

        dest = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(dest))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dest) + ".",
                                   suffix=".tmp", dir=parent or ".")
        try:
            with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(_MANIFEST, manifest_bytes)
                zf.writestr(_TENSORS, blob)
                if sig_bytes is not None:
                    zf.writestr(_SIGNATURE, sig_bytes)
            os.replace(tmp, dest)
            secure_chmod(dest, 0o600)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: str, *, trust_legacy: bool = False,
             decryption_key: bytes | None = None,
             trusted_keys: list[str | bytes] | None = None,
             expected_model: dict[str, str] | None = None) -> "VoiceProfile":
        """Load a v2 or v3 profile safely (no unpickling).

        Legacy v1 files are refused unless ``trust_legacy=True`` (and always
        forbidden in sovereign mode).
        """
        p = os.fspath(path)
        size = os.path.getsize(p)
        if size > MAX_FILE_BYTES:
            raise ProfileFormatError(f"{p}: {size} bytes exceeds the {MAX_FILE_BYTES}-byte profile limit")
        kind = _sniff(p)
        if kind == "v2":
            fields, score, metadata = cls.read_fields(
                p, decryption_key=decryption_key, trusted_keys=trusted_keys,
                expected_model=expected_model,
            )
            return cls(conditionals=_fields_to_conditionals(fields), score=score, metadata=metadata)
        if kind != "legacy":
            raise ProfileFormatError(f"{p}: not an OpenVox voice profile")
        require_legacy_profile_allowed()
        if not trust_legacy:
            raise ProfileFormatError(
                f"{p} is a legacy v1 voice profile (a Python pickle). Opening it can "
                "execute arbitrary code, so it is refused by default. If you created it "
                "yourself, convert it once with VoiceProfile.migrate(src, dst), or load it "
                "with VoiceProfile.load(path, trust_legacy=True).")
        log.warning("Loading legacy pickle voice profile %s with trust_legacy=True.", p)
        import torch
        payload = torch.load(p, map_location="cpu", weights_only=False)
        return cls._from_legacy_payload(payload)

    @classmethod
    def inspect(cls, path: str) -> dict[str, Any]:
        """Return validated manifest metadata without loading tensors or torch."""
        p = os.fspath(path)
        try:
            with zipfile.ZipFile(p) as zf:
                infos = {i.filename: i for i in zf.infolist()}
                if _MANIFEST not in infos:
                    raise ProfileFormatError(f"{p}: missing manifest")
                manifest_raw = _read_limited(zf, infos[_MANIFEST], MAX_MANIFEST_BYTES)
        except zipfile.BadZipFile as exc:
            raise ProfileFormatError(f"{p}: corrupt profile archive ({exc})") from exc
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProfileFormatError(f"{p}: unreadable manifest ({exc})") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT_ID:
            raise ProfileFormatError(f"{p}: not an OpenVox voice profile")
        return manifest

    @classmethod
    def read_fields(cls, path: str, *, decryption_key: bytes | None = None,
                    trusted_keys: list[str | bytes] | None = None,
                    expected_model: dict[str, str] | None = None) -> tuple[dict, float, dict]:
        """Validate a v2/v3 file and return ``(fields, score, metadata)`` without
        building model objects (torch-free; useful for inspection)."""
        from safetensors.numpy import load as st_load

        p = os.fspath(path)
        try:
            with zipfile.ZipFile(p) as zf:
                infos = {i.filename: i for i in zf.infolist()}
                allowed_sets = ({_MANIFEST, _TENSORS}, {_MANIFEST, _TENSORS, _SIGNATURE})
                if set(infos) not in allowed_sets:
                    raise ProfileFormatError(f"{p}: unexpected entries {sorted(infos)}")
                manifest_raw = _read_limited(zf, infos[_MANIFEST], MAX_MANIFEST_BYTES)
                blob = _read_limited(zf, infos[_TENSORS], MAX_TENSOR_BYTES)
                sig_raw = _read_limited(zf, infos[_SIGNATURE], 4096) if _SIGNATURE in infos else None
        except zipfile.BadZipFile as exc:
            raise ProfileFormatError(f"{p}: corrupt profile archive ({exc})") from exc

        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProfileFormatError(f"{p}: unreadable manifest ({exc})") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT_ID:
            raise ProfileFormatError(f"{p}: not an OpenVox voice profile")
        schema = manifest.get("schema")
        if schema not in (cls.SCHEMA_VERSION, cls.V3_SCHEMA_VERSION):
            raise ProfileFormatError(
                f"unsupported .ovx schema {schema!r} (expected {cls.SCHEMA_VERSION} or {cls.V3_SCHEMA_VERSION}); "
                "regenerate the profile with the current version")
        if schema == cls.SCHEMA_VERSION and sig_raw is not None:
            raise ProfileFormatError(f"{p}: unexpected entries {sorted(infos)}")
        score = manifest.get("score")
        metadata = manifest.get("metadata", {})
        layout = manifest.get("fields")
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise ProfileFormatError(f"{p}: invalid score")
        if not isinstance(metadata, dict):
            raise ProfileFormatError(f"{p}: metadata must be an object")
        if not isinstance(layout, dict) or len(layout) > MAX_FIELDS:
            raise ProfileFormatError(f"{p}: invalid field layout")
        if hashlib.sha256(blob).hexdigest() != manifest.get("tensors_sha256"):
            raise ProfileFormatError(f"{p}: tensor data does not match its checksum (corrupt or modified)")

        if trusted_keys and sig_raw is None:
            # keys given = a signature is required; a missing one was likely stripped
            raise ProfileFormatError(f"{p}: profile is unsigned but trusted keys were given")
        if sig_raw is not None and trusted_keys:
            from openvox.models.bundle import _verify_bytes
            sig = base64.b64decode(sig_raw.decode("ascii").strip())
            payload = manifest_raw + b"\n" + hashlib.sha256(blob).digest()
            if not any(_verify_bytes(payload, sig, k) for k in trusted_keys):
                raise ProfileFormatError(f"{p}: profile signature verification failed")

        compat = manifest.get("model_compat")
        if expected_model and isinstance(compat, dict):
            if compat.get("model_id") != expected_model.get("model_id") or (
                expected_model.get("version") and compat.get("version") != expected_model.get("version")
            ):
                msg = (f"{p}: profile was built for {compat}, current model is {expected_model}")
                if is_sovereign():
                    raise ProfileFormatError(msg)
                log.warning(msg)

        if "encryption" in manifest:
            blob = _decrypt_blob(blob, manifest["encryption"], decryption_key)

        arrays = st_load(blob) if blob else {}
        expected = {k for k, v in layout.items() if isinstance(v, dict) and v.get("kind") == "tensor"}
        if set(arrays) != expected:
            raise ProfileFormatError(f"{p}: tensors {sorted(arrays)} do not match the layout")

        fields: dict[str, dict] = {g: {} for g in _GROUPS}
        for key, spec in layout.items():
            group, _, name = key.partition(".")
            if group not in _GROUPS or not name.isidentifier() or not isinstance(spec, dict):
                raise ProfileFormatError(f"{p}: invalid field name {key!r}")
            kind = spec.get("kind")
            if kind == "none":
                fields[group][name] = None
            elif kind == "scalar":
                value = spec.get("value")
                if not isinstance(value, (bool, int, float)):
                    raise ProfileFormatError(f"{p}: field {key} has a non-numeric scalar")
                fields[group][name] = value
            elif kind == "tensor":
                arr = arrays[key]
                if arr.dtype.name not in _ALLOWED_DTYPES:
                    raise ProfileFormatError(f"{p}: field {key} has dtype {arr.dtype}")
                if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
                    raise ProfileFormatError(f"{p}: field {key} contains NaN/inf")
                fields[group][name] = arr
            else:
                raise ProfileFormatError(f"{p}: field {key} has unknown kind {kind!r}")
        return fields, float(score), metadata

    @classmethod
    def migrate(cls, src: str, dst: str) -> "VoiceProfile":
        """Convert a legacy v1 (pickle) profile you trust into a safe v2 file."""
        profile = cls.load(src, trust_legacy=True)
        profile.save(dst)
        return profile

    @classmethod
    def _from_legacy_payload(cls, payload: dict) -> "VoiceProfile":
        schema = payload.get("schema") if isinstance(payload, dict) else None
        if schema != cls.LEGACY_SCHEMA_VERSION:
            raise ProfileFormatError(
                f"unsupported .ovx schema {schema!r} (expected {cls.LEGACY_SCHEMA_VERSION} "
                "for a legacy file); regenerate the profile with the current version")
        return cls(
            conditionals=payload["conditionals"],
            score=payload["score"],
            metadata=payload.get("metadata", {}),
        )


def _sniff(path: str) -> str:
    """'v2', 'legacy' (a torch.save pickle, zip-based or not) or 'unknown'."""
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
        except zipfile.BadZipFile:
            return "unknown"
        if _MANIFEST in names:
            return "v2"
        if any(n == "data.pkl" or n.endswith("/data.pkl") for n in names):
            return "legacy"            # torch.save's zip container
        return "unknown"
    with open(path, "rb") as fh:
        head = fh.read(2)
    return "legacy" if head[:1] == b"\x80" else "unknown"   # raw pickle protocol 2+


def _read_limited(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    if info.file_size > limit:
        raise ProfileFormatError(f"profile entry {info.filename} is too large ({info.file_size} bytes)")
    with zf.open(info) as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ProfileFormatError(f"profile entry {info.filename} is too large")
    return data


def _to_numpy(value):
    """Tensor / array / scalar -> a plain, CPU, numpy-or-Python value."""
    if value is None or isinstance(value, (bool, int, float, np.ndarray)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):                       # torch.Tensor
        t = value.detach().cpu()
        if str(t.dtype) == "torch.bfloat16":
            t = t.float()
        return t.numpy()
    raise TypeError(f"unsupported conditioning value of type {type(value).__name__}")


def _conditionals_to_fields(conds) -> dict:
    """Chatterbox ``Conditionals(t3: T3Cond, gen: dict)`` -> plain field dicts."""
    if isinstance(conds, dict) and set(conds) <= set(_GROUPS):
        t3, gen = conds.get("t3", {}), conds.get("gen", {})
    else:
        try:
            t3, gen = vars(conds.t3), dict(conds.gen)
        except (AttributeError, TypeError) as exc:
            raise TypeError("conditionals must have .t3 (a dataclass) and .gen (a dict)") from exc
    return {"t3": {k: _to_numpy(v) for k, v in t3.items()},
            "gen": {k: _to_numpy(v) for k, v in gen.items()}}


def _fields_to_conditionals(fields: dict):
    """Plain field dicts -> a Chatterbox ``Conditionals`` (imports torch lazily)."""
    import torch
    from chatterbox.tts import Conditionals
    from chatterbox.models.t3.modules.cond_enc import T3Cond

    def to_torch(v):
        return torch.from_numpy(np.array(v, copy=True)) if isinstance(v, np.ndarray) else v

    t3 = {k: to_torch(v) for k, v in fields["t3"].items()}
    gen = {k: to_torch(v) for k, v in fields["gen"].items()}
    try:
        return Conditionals(T3Cond(**t3), gen)
    except TypeError as exc:
        raise ProfileFormatError(
            f"profile fields do not match the installed Chatterbox version ({exc})") from exc
