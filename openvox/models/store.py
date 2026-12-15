"""Offline content-verified model store (store/<model_id>/<version>/...)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass, replace
from typing import Callable

from openvox._paths import cache_dir
from openvox.core.audit import AuditLog, default_audit_log
from openvox.core.errors import ModelError, ModelIntegrityError, ModelNotProvisioned
from openvox.core.policy import require_network_allowed
from openvox.models.manifest import ModelFile, ModelManifest


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class InstalledModel:
    manifest: ModelManifest
    path: str
    pinned: bool = False


@dataclass(frozen=True)
class VerificationResult:
    model_id: str
    version: str
    ok: bool
    checked_files: int
    full_hash: bool


class ModelStore:
    """Manages locally provisioned models with SHA-256 verification, pinning, and rollback."""

    def __init__(self, root: str | os.PathLike | None = None, *,
                 sovereign: bool | None = None,
                 verify_on_load: bool = False,
                 audit: AuditLog | None = None) -> None:
        if root is None:
            root = os.environ.get("OPENVOX_MODELS_STORE_DIR") or cache_dir("models/store")
        self.root = os.path.abspath(os.fspath(root))
        os.makedirs(self.root, exist_ok=True)
        self._sovereign = sovereign
        self._verify_on_load = verify_on_load
        self._audit = audit

    def _audit_log(self) -> AuditLog:
        return self._audit if self._audit is not None else default_audit_log()

    def _pins_path(self) -> str:
        return os.path.join(self.root, "pins.json")

    def _load_pins(self) -> dict[str, dict[str, str | None]]:
        p = self._pins_path()
        if not os.path.exists(p):
            return {}
        try:
            with open(p, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_pins(self, pins: dict[str, dict[str, str | None]]) -> None:
        fd, tmp = tempfile.mkstemp(prefix="pins.", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(pins, fh, indent=2, sort_keys=True)
            os.replace(tmp, self._pins_path())
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def model_dir(self, model_id: str, version: str) -> str:
        return os.path.join(self.root, model_id, version)

    def _installed_versions(self, model_id: str) -> list[str]:
        base = os.path.join(self.root, model_id)
        if not os.path.isdir(base):
            return []
        versions = []
        for entry in sorted(os.listdir(base)):
            mp = os.path.join(base, entry, "manifest.json")
            if os.path.isfile(mp):
                versions.append(entry)
        return versions

    def _read_manifest(self, model_dir: str) -> ModelManifest:
        mp = os.path.join(model_dir, "manifest.json")
        if not os.path.isfile(mp):
            raise ModelNotProvisioned(f"model manifest missing at {mp}")
        try:
            with open(mp, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError) as exc:
            raise ModelIntegrityError(f"corrupt model manifest at {mp}: {exc}") from exc
        return ModelManifest.from_dict(raw)

    def install(self, manifest: ModelManifest, source_dir: str | os.PathLike | None = None, *,
                downloader: Callable[[ModelFile, str], None] | None = None,
                pin: bool = False) -> InstalledModel:
        manifest.validate()
        dest_dir = self.model_dir(manifest.model_id, manifest.version)
        parent = os.path.dirname(dest_dir)
        os.makedirs(parent, exist_ok=True)
        stage_dir = tempfile.mkdtemp(prefix=f".stage-{manifest.version}-", dir=parent)
        try:
            final_files: list[ModelFile] = []
            for mf in manifest.files:
                dst = os.path.join(stage_dir, mf.path)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if source_dir is not None:
                    src = os.path.join(os.fspath(source_dir), mf.path)
                    if not os.path.isfile(src):
                        raise ModelNotProvisioned(f"source model file missing: {src}")
                    shutil.copy2(src, dst)
                elif downloader is not None:
                    require_network_allowed("model download", sovereign=self._sovereign)
                    downloader(mf, dst)
                elif mf.url:
                    require_network_allowed("model download", sovereign=self._sovereign)
                    with urllib.request.urlopen(mf.url, timeout=30) as resp, open(dst, "wb") as out:
                        shutil.copyfileobj(resp, out, 1 << 20)
                else:
                    raise ModelNotProvisioned(
                        f"no source_dir or URL provided for {manifest.model_id}/{mf.path}"
                    )

                actual_size = os.path.getsize(dst)
                if mf.size and actual_size != mf.size:
                    raise ModelIntegrityError(
                        f"{mf.path}: size {actual_size} != expected {mf.size}"
                    )
                actual_hash = sha256_file(dst)
                if mf.sha256 and actual_hash != mf.sha256.lower():
                    raise ModelIntegrityError(
                        f"{mf.path}: sha256 {actual_hash} != expected {mf.sha256}"
                    )
                final_files.append(replace(mf, size=actual_size, sha256=actual_hash))

            final_manifest = replace(manifest, files=tuple(final_files))
            with open(os.path.join(stage_dir, "manifest.json"), "w", encoding="utf-8") as fh:
                json.dump(final_manifest.to_dict(), fh, indent=2, sort_keys=True)

            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)
            os.replace(stage_dir, dest_dir)
            if pin:
                self.pin(manifest.model_id, manifest.version)
            self._audit_log().record(
                "model.install",
                model_id=manifest.model_id,
                version=manifest.version,
                files=len(final_files),
            )
            return InstalledModel(manifest=final_manifest, path=dest_dir, pinned=pin)
        except BaseException as exc:
            if os.path.exists(stage_dir):
                shutil.rmtree(stage_dir, ignore_errors=True)
            self._audit_log().record(
                "model.install",
                outcome="error",
                model_id=manifest.model_id,
                version=manifest.version,
                error=type(exc).__name__,
            )
            raise

    def verify(self, model_id: str, version: str | None = None, *,
               full_hash: bool = True) -> VerificationResult:
        inst = self.resolve(model_id, version, _skip_verify=True)
        for mf in inst.manifest.files:
            fp = os.path.join(inst.path, mf.path)
            if not os.path.isfile(fp):
                self._audit_log().record("model.verify", outcome="error",
                                         model_id=model_id, version=inst.manifest.version,
                                         reason="missing_file")
                raise ModelNotProvisioned(f"missing model file: {fp}")
            actual_size = os.path.getsize(fp)
            if mf.size and actual_size != mf.size:
                self._audit_log().record("model.verify", outcome="error",
                                         model_id=model_id, version=inst.manifest.version,
                                         reason="size_mismatch")
                raise ModelIntegrityError(
                    f"{fp}: size {actual_size} != manifest {mf.size}"
                )
            if full_hash and mf.sha256:
                actual_hash = sha256_file(fp)
                if actual_hash != mf.sha256.lower():
                    self._audit_log().record("model.verify", outcome="error",
                                             model_id=model_id, version=inst.manifest.version,
                                             reason="sha256_mismatch")
                    raise ModelIntegrityError(
                        f"{fp}: sha256 {actual_hash} != manifest {mf.sha256}"
                    )
        self._audit_log().record("model.verify", model_id=model_id,
                                 version=inst.manifest.version, full_hash=full_hash)
        return VerificationResult(
            model_id=model_id,
            version=inst.manifest.version,
            ok=True,
            checked_files=len(inst.manifest.files),
            full_hash=full_hash,
        )

    def resolve(self, model_id: str, version: str | None = None, *,
                _skip_verify: bool = False) -> InstalledModel:
        pins = self._load_pins()
        pin_entry = pins.get(model_id, {})
        pinned_ver = pin_entry.get("current") if isinstance(pin_entry, dict) else None
        if version is None:
            if pinned_ver and os.path.isfile(os.path.join(self.model_dir(model_id, pinned_ver), "manifest.json")):
                version = pinned_ver
            else:
                versions = self._installed_versions(model_id)
                if not versions:
                    raise ModelNotProvisioned(
                        f"model {model_id!r} is not provisioned in store {self.root}"
                    )
                version = versions[-1]
        mdir = self.model_dir(model_id, version)
        manifest = self._read_manifest(mdir)
        inst = InstalledModel(manifest=manifest, path=mdir, pinned=(version == pinned_ver))
        if not _skip_verify:
            from openvox.core.policy import is_sovereign
            full_hash = self._verify_on_load or is_sovereign(self._sovereign)
            self.verify(model_id, version, full_hash=full_hash)
        return inst

    def list(self) -> list[InstalledModel]:
        pins = self._load_pins()
        out: list[InstalledModel] = []
        if not os.path.isdir(self.root):
            return out
        for model_id in sorted(os.listdir(self.root)):
            mdir = os.path.join(self.root, model_id)
            if not os.path.isdir(mdir):
                continue
            pin_entry = pins.get(model_id, {})
            pinned_ver = pin_entry.get("current") if isinstance(pin_entry, dict) else None
            for version in self._installed_versions(model_id):
                vdir = self.model_dir(model_id, version)
                manifest = self._read_manifest(vdir)
                out.append(InstalledModel(manifest=manifest, path=vdir, pinned=(version == pinned_ver)))
        return out

    def pin(self, model_id: str, version: str) -> InstalledModel:
        inst = self.resolve(model_id, version, _skip_verify=True)
        pins = self._load_pins()
        prev = pins.get(model_id, {}).get("current") if isinstance(pins.get(model_id), dict) else None
        pins[model_id] = {"current": version, "previous": prev if prev != version else None}
        self._save_pins(pins)
        self._audit_log().record("model.pin", model_id=model_id, version=version, previous=prev)
        return replace(inst, pinned=True)

    def rollback(self, model_id: str) -> InstalledModel:
        pins = self._load_pins()
        entry = pins.get(model_id)
        if not isinstance(entry, dict) or not entry.get("previous"):
            raise ModelError(f"no previous pinned version to roll back to for {model_id!r}")
        prev = entry["previous"]
        cur = entry.get("current")
        self.resolve(model_id, prev, _skip_verify=True)
        pins[model_id] = {"current": prev, "previous": cur}
        self._save_pins(pins)
        self._audit_log().record("model.rollback", model_id=model_id, version=prev, from_version=cur)
        return self.resolve(model_id, prev)

    def remove(self, model_id: str, version: str | None = None, *, force: bool = False) -> int:
        pins = self._load_pins()
        pinned_ver = pins.get(model_id, {}).get("current") if isinstance(pins.get(model_id), dict) else None
        targets = [version] if version is not None else self._installed_versions(model_id)
        if not targets:
            raise ModelNotProvisioned(f"model {model_id!r} is not installed")
        removed = 0
        for ver in targets:
            if ver == pinned_ver and not force:
                raise ModelError(f"cannot remove pinned version {model_id}@{ver} without force=True")
            vdir = self.model_dir(model_id, ver)
            if os.path.isdir(vdir):
                shutil.rmtree(vdir)
                removed += 1
        if model_id in pins and (version is None or version == pinned_ver):
            pins.pop(model_id, None)
            self._save_pins(pins)
        base = os.path.join(self.root, model_id)
        if os.path.isdir(base) and not os.listdir(base):
            os.rmdir(base)
        self._audit_log().record("model.remove", model_id=model_id, version=version or "*", removed=removed)
        return removed
