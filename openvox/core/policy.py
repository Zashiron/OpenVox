"""Runtime security policy enforcement (development vs sovereign mode)."""
from __future__ import annotations

import ipaddress
import os
import urllib.parse

from openvox.core.errors import PolicyError

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def active_policy() -> str:
    val = os.environ.get("OPENVOX_RUNTIME_POLICY", "").strip().lower()
    if val == "sovereign":
        return "sovereign"
    return "development"


def is_sovereign(sovereign: bool | None = None) -> bool:
    if sovereign is not None:
        return bool(sovereign)
    return active_policy() == "sovereign"


def is_loopback_url(url: str) -> bool:
    """True when ``url`` targets only the local machine (loopback / local IPC)."""
    if not url or not isinstance(url, str):
        return False
    parsed = urllib.parse.urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme in ("unix", "pipe"):
        return True
    if scheme not in ("http", "https", "ws", "wss"):
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_network_allowed(purpose: str, *, sovereign: bool | None = None,
                            offline: bool | None = None) -> None:
    """Raise PolicyError when downloads or remote network calls are forbidden."""
    from openvox._paths import offline_mode
    if is_sovereign(sovereign):
        raise PolicyError(f"sovereign policy forbids {purpose}")
    if offline_mode() if offline is None else offline:
        raise PolicyError(f"offline mode forbids {purpose}")


def require_loopback_url(url: str, *, purpose: str = "LLM endpoint",
                         sovereign: bool | None = None) -> None:
    """In sovereign mode, allow only loopback URLs."""
    if is_sovereign(sovereign) and not is_loopback_url(url):
        raise PolicyError(
            f"sovereign policy forbids non-loopback {purpose}: {url!r}"
        )


def require_legacy_profile_allowed(*, sovereign: bool | None = None) -> None:
    """In sovereign mode, loading legacy v1 pickle profiles is forbidden."""
    if is_sovereign(sovereign):
        raise PolicyError(
            "sovereign policy forbids loading legacy pickle (.ovx v1) voice profiles"
        )
