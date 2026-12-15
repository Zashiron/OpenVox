import os

from platformdirs import user_cache_dir

_TRUE = {"1", "true", "yes", "on"}


def cache_dir(sub: str = "") -> str:
    """Return a stable per-user cache directory under the OpenVox root.

    ``cache_dir("stt/models")`` -> ``<user cache>/openvox/stt/models``.
    The directory (including parents) is created if missing. Set
    ``OPENVOX_CACHE_DIR`` to relocate the whole cache (e.g. to a provisioned,
    read-mostly model volume on an air-gapped machine).
    """
    root = os.environ.get("OPENVOX_CACHE_DIR") or user_cache_dir("openvox")
    parts = [p for p in sub.replace("\\", "/").split("/") if p] if sub else []
    path = os.path.normpath(os.path.join(root, *parts)) if parts else os.path.normpath(root)
    os.makedirs(path, exist_ok=True)
    return path


def secure_chmod(path: str, mode: int = 0o600) -> None:
    """Best-effort owner-only permissions on sensitive files (profiles, keys, audit)."""
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def secure_delete(path: str) -> None:
    """Overwrite file contents with zeros before unlinking (best-effort)."""
    p = os.fspath(path)
    if not os.path.exists(p):
        return
    try:
        size = os.path.getsize(p)
        if size > 0:
            with open(p, "r+b") as fh:
                remaining = size
                zero_block = b"\x00" * min(65536, size)
                while remaining > 0:
                    chunk = zero_block if remaining >= len(zero_block) else b"\x00" * remaining
                    fh.write(chunk)
                    remaining -= len(chunk)
                fh.flush()
                os.fsync(fh.fileno())
    except OSError:
        pass
    os.remove(p)


def purge_cache(sub: str = "", *, max_age_s: float | None = None,
                max_bytes: int | None = None) -> dict[str, int]:
    """Remove expired or over-budget files from a cache subdirectory."""
    import time
    target = cache_dir(sub)
    now = time.time()
    entries: list[tuple[float, int, str]] = []
    removed_files = 0
    removed_bytes = 0
    for dirpath, _, filenames in os.walk(target):
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            if max_age_s is not None and (now - st.st_mtime) > max_age_s:
                try:
                    os.remove(fp)
                    removed_files += 1
                    removed_bytes += st.st_size
                    continue
                except OSError:
                    pass
            entries.append((st.st_mtime, st.st_size, fp))
    if max_bytes is not None and max_bytes >= 0:
        total = sum(sz for _, sz, _ in entries)
        if total > max_bytes:
            entries.sort(key=lambda item: item[0])  # oldest first
            for _, sz, fp in entries:
                if total <= max_bytes:
                    break
                try:
                    os.remove(fp)
                    total -= sz
                    removed_files += 1
                    removed_bytes += sz
                except OSError:
                    pass
    return {"removed_files": removed_files, "removed_bytes": removed_bytes}


def offline_mode() -> bool:
    """True when OpenVox must never touch the network (``OPENVOX_OFFLINE=1``).

    In offline mode model assets must already be present in the cache; any
    attempt to download raises instead. Hugging Face-based backends are put in
    their own offline mode too (see :func:`apply_offline_env`)."""
    return os.environ.get("OPENVOX_OFFLINE", "").strip().lower() in _TRUE


def apply_offline_env() -> None:
    """Propagate OpenVox offline mode to huggingface_hub before it is imported."""
    if offline_mode():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
