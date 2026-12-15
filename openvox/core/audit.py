"""Append-only security audit log (JSON lines).

Records security-relevant operations (model installs/verifications, bundle
installs, profile imports/exports/deletions, clone requests by profile id,
policy violations). Never logs raw audio or transcript text.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from openvox._paths import cache_dir, secure_chmod

_FORBIDDEN_FIELDS = frozenset({"audio", "samples", "pcm", "transcript", "text", "key", "secret"})


class AuditLog:
    """Thread-safe append-only JSONL audit trail."""

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        if path is None:
            path = os.path.join(cache_dir("audit"), "openvox-audit.jsonl")
        self.path = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, event_type: str, *, outcome: str = "ok", **fields: Any) -> dict[str, Any]:
        sanitized: dict[str, Any] = {}
        for k, v in fields.items():
            if k.lower() in _FORBIDDEN_FIELDS:
                continue
            if isinstance(v, (bytes, bytearray, memoryview)):
                continue
            sanitized[k] = v
        entry = {
            "ts": time.time(),
            "event": event_type,
            "outcome": outcome,
            **sanitized,
        }
        line = json.dumps(entry, sort_keys=True, default=str) + "\n"
        with self._lock:
            created = not os.path.exists(self.path)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            if created:
                secure_chmod(self.path, 0o600)
        return entry

    def read(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if not os.path.exists(self.path):
                return []
            with open(self.path, "r", encoding="utf-8") as fh:
                lines = fh.readlines()
        out: list[dict[str, Any]] = []
        for raw in lines[-max(1, limit):]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
        return out


_DEFAULT_AUDIT: AuditLog | None = None
_DEFAULT_LOCK = threading.Lock()


def default_audit_log() -> AuditLog:
    global _DEFAULT_AUDIT
    env_path = os.environ.get("OPENVOX_LOGGING_AUDIT_PATH")
    with _DEFAULT_LOCK:
        if _DEFAULT_AUDIT is None or (env_path and _DEFAULT_AUDIT.path != env_path):
            _DEFAULT_AUDIT = AuditLog(env_path)
        return _DEFAULT_AUDIT
