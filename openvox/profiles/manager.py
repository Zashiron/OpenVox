"""Managed voice profile directory with index, import/export, secure delete, and migration."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any

from openvox._paths import cache_dir, secure_chmod, secure_delete
from openvox.core.audit import AuditLog, default_audit_log
from openvox.core.errors import ProfileFormatError
from openvox.core.policy import require_legacy_profile_allowed
from openvox.enroll.profile import VoiceProfile


@dataclass(frozen=True)
class ProfileEntry:
    profile_id: str
    name: str
    path: str
    schema: int
    score: float
    created_at: float | None = None
    model_compat: dict[str, str] | None = None
    encrypted: bool = False
    has_consent: bool = False


class ProfileManager:
    """Manages stored ``.ovx`` voice profiles with audit logging and secure cleanup."""

    def __init__(self, root: str | os.PathLike | None = None, *,
                 sovereign: bool | None = None,
                 audit: AuditLog | None = None) -> None:
        self.root = os.path.abspath(os.fspath(root) if root is not None else cache_dir("profiles"))
        os.makedirs(self.root, exist_ok=True)
        self._sovereign = sovereign
        self._audit = audit

    def _audit_log(self) -> AuditLog:
        return self._audit if self._audit is not None else default_audit_log()

    def _index_path(self) -> str:
        return os.path.join(self.root, "index.json")

    def _load_index(self) -> dict[str, dict[str, Any]]:
        p = self._index_path()
        if not os.path.exists(p):
            return {}
        try:
            with open(p, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_index(self, idx: dict[str, dict[str, Any]]) -> None:
        fd, tmp = tempfile.mkstemp(prefix="index.", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(idx, fh, indent=2, sort_keys=True)
            os.replace(tmp, self._index_path())
            secure_chmod(self._index_path(), 0o600)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def list(self) -> list[ProfileEntry]:
        idx = self._load_index()
        entries: list[ProfileEntry] = []
        seen_paths: set[str] = set()
        for pid, meta in sorted(idx.items()):
            p = meta.get("path", "")
            if p and os.path.isfile(p):
                seen_paths.add(os.path.abspath(p))
                entries.append(ProfileEntry(
                    profile_id=pid,
                    name=meta.get("name", pid),
                    path=p,
                    schema=int(meta.get("schema", 2)),
                    score=float(meta.get("score", 0.0)),
                    created_at=meta.get("created_at"),
                    model_compat=meta.get("model_compat"),
                    encrypted=bool(meta.get("encrypted", False)),
                    has_consent=bool(meta.get("has_consent", False)),
                ))
        for fn in sorted(os.listdir(self.root)):
            if not fn.endswith(".ovx"):
                continue
            fp = os.path.abspath(os.path.join(self.root, fn))
            if fp in seen_paths:
                continue
            try:
                m = VoiceProfile.inspect(fp)
            except ProfileFormatError:
                continue
            pid = str(m.get("profile_id") or os.path.splitext(fn)[0])
            entries.append(ProfileEntry(
                profile_id=pid,
                name=os.path.splitext(fn)[0],
                path=fp,
                schema=int(m.get("schema", 2)),
                score=float(m.get("score", 0.0)),
                created_at=m.get("created_at"),
                model_compat=m.get("model_compat"),
                encrypted="encryption" in m,
                has_consent="consent" in m,
            ))
        return entries

    def resolve(self, name_or_id: str) -> str | None:
        """Resolve a profile_id or name to its ``.ovx`` file path if managed."""
        for entry in self.list():
            if entry.profile_id == name_or_id or entry.name == name_or_id:
                return entry.path
        return None

    def import_profile(self, src_path: str | os.PathLike, *, name: str | None = None,
                       decryption_key: bytes | None = None) -> ProfileEntry:
        src = os.fspath(src_path)
        manifest = VoiceProfile.inspect(src)
        if "encryption" not in manifest:
            VoiceProfile.read_fields(src)
        elif decryption_key is not None:
            VoiceProfile.read_fields(src, decryption_key=decryption_key)

        pid = str(manifest.get("profile_id") or uuid.uuid4())
        prof_name = name or os.path.splitext(os.path.basename(src))[0]
        safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in prof_name)
        dst = os.path.join(self.root, f"{safe_name}-{pid[:8]}.ovx")
        shutil.copy2(src, dst)
        secure_chmod(dst, 0o600)

        idx = self._load_index()
        record = {
            "name": prof_name,
            "path": dst,
            "schema": int(manifest.get("schema", 2)),
            "score": float(manifest.get("score", 0.0)),
            "created_at": manifest.get("created_at"),
            "model_compat": manifest.get("model_compat"),
            "encrypted": "encryption" in manifest,
            "has_consent": "consent" in manifest,
        }
        idx[pid] = record
        self._save_index(idx)
        self._audit_log().record("profile.import", profile_id=pid, name=prof_name,
                                 schema=record["schema"], encrypted=record["encrypted"])
        return ProfileEntry(profile_id=pid, **record)

    def export_profile(self, name_or_id: str, dst_path: str | os.PathLike) -> str:
        src = self.resolve(name_or_id)
        if src is None:
            raise FileNotFoundError(f"voice profile not found in manager: {name_or_id!r}")
        dst = os.path.abspath(os.fspath(dst_path))
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        shutil.copy2(src, dst)
        secure_chmod(dst, 0o600)
        self._audit_log().record("profile.export", profile=name_or_id)
        return dst

    def delete(self, name_or_id: str) -> bool:
        idx = self._load_index()
        target_pid = None
        target_path = None
        for pid, meta in idx.items():
            if pid == name_or_id or meta.get("name") == name_or_id:
                target_pid = pid
                target_path = meta.get("path")
                break
        if target_path is None:
            target_path = self.resolve(name_or_id)
        if target_path is None:
            return False
        if os.path.exists(target_path):
            secure_delete(target_path)
        if target_pid is not None:
            idx.pop(target_pid, None)
            self._save_index(idx)
        self._audit_log().record("profile.delete", profile_id=target_pid or name_or_id)
        return True

    def migrate(self, src_path: str | os.PathLike, dst_path: str | os.PathLike) -> VoiceProfile:
        require_legacy_profile_allowed(sovereign=self._sovereign)
        prof = VoiceProfile.migrate(os.fspath(src_path), os.fspath(dst_path))
        self._audit_log().record("profile.migrate", dst=os.path.basename(os.fspath(dst_path)))
        return prof
