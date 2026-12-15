import hashlib
import os
import tempfile
import urllib.request

from openvox._paths import cache_dir, offline_mode

_MODEL_URL = ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
              "model-files-v1.0/kokoro-v1.0.onnx")
_VOICES_URL = ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
               "model-files-v1.0/voices-v1.0.bin")

# Built-in English voices (American af_/am_, British bf_/bm_) shipped with
# Kokoro v1.0. Integration tests cross-check this against the model's own list.
KOKORO_VOICES: frozenset[str] = frozenset({
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
})

def voices() -> list[str]:
    return sorted(KOKORO_VOICES)

def validate_voice(name: str) -> None:
    if name not in KOKORO_VOICES:
        raise ValueError(
            f"Unknown voice '{name}'. Available voices: {voices()}"
        )

def ensure_assets(*, use_store: bool = True) -> tuple[str, str]:
    """Return local paths of the Kokoro model + voices, downloading if needed.

    The verified model store is used first (``openvox models import`` /
    ``openvox bundle install``); in sovereign mode it is the only source.

    Pin expected SHA-256 digests with ``OPENVOX_KOKORO_MODEL_SHA256`` /
    ``OPENVOX_KOKORO_VOICES_SHA256``; with ``OPENVOX_OFFLINE=1`` nothing is
    downloaded and missing assets raise with the path to provision."""
    if use_store:
        from openvox.core.policy import is_sovereign
        from openvox.models.local import KOKORO_ID, installed_path, require_in_store
        stored = installed_path(KOKORO_ID)
        if stored is not None:
            return (os.path.join(stored, "kokoro-v1.0.onnx"),
                    os.path.join(stored, "voices-v1.0.bin"))
        if is_sovereign():
            require_in_store(KOKORO_ID, "the Kokoro voice model")
    root = cache_dir("tts/models")
    model_path = os.path.join(root, "kokoro-v1.0.onnx")
    voices_path = os.path.join(root, "voices-v1.0.bin")
    _download_if_missing(_MODEL_URL, model_path, min_bytes=100_000_000,
                         sha256=os.environ.get("OPENVOX_KOKORO_MODEL_SHA256"))
    _download_if_missing(_VOICES_URL, voices_path, min_bytes=1_000_000,
                         sha256=os.environ.get("OPENVOX_KOKORO_VOICES_SHA256"))
    return model_path, voices_path


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record_path(dest: str) -> str:
    return dest + ".sha256"


def _verify_existing(dest: str, min_bytes: int, sha256: str | None) -> None:
    """Check an already-present asset against its size floor, its download
    record (size + digest written when OpenVox fetched it) and, if given, a
    pinned digest. Raises RuntimeError on any mismatch."""
    size = os.path.getsize(dest)
    if size < min_bytes:
        raise RuntimeError(
            f"TTS asset {dest} is only {size} bytes (expected >= {min_bytes}); it looks "
            "truncated. Delete it to re-download, or replace it with a complete copy.")
    record = None
    rec_path = _record_path(dest)
    if os.path.exists(rec_path):
        with open(rec_path, encoding="utf-8") as fh:
            parts = fh.read().split()
        if len(parts) == 2 and parts[1].isdigit():
            record = (parts[0].lower(), int(parts[1]))
    if record is not None and record[1] != size:
        raise RuntimeError(
            f"TTS asset {dest} changed size since it was downloaded "
            f"({size} != {record[1]} bytes). Delete it to re-download.")
    if sha256:
        digest = _sha256_file(dest)
        if digest != sha256.lower():
            raise RuntimeError(f"TTS asset {dest} has SHA-256 {digest}, expected {sha256}.")


def _download_if_missing(url: str, dest: str, min_bytes: int = 0,
                         sha256: str | None = None) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        _verify_existing(dest, min_bytes, sha256)
        return
    if offline_mode():
        raise RuntimeError(
            f"TTS asset missing: {dest}. OPENVOX_OFFLINE is set, so it will not be "
            f"downloaded; copy it there from a provisioned machine (source: {url}).")
    # A unique temp file per download, so concurrent processes never write
    # into the same partial file; os.replace makes the final rename atomic.
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dest) + ".",
                               suffix=".part", dir=os.path.dirname(dest) or ".")
    h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=30) as resp:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                h.update(chunk)
                f.write(chunk)
        size = os.path.getsize(tmp)
        if size < min_bytes:
            raise RuntimeError(
                f"Downloaded asset from {url} is too small ({size} bytes < {min_bytes}); "
                "likely a truncated or error response."
            )
        digest = h.hexdigest()
        if sha256 and digest != sha256.lower():
            raise RuntimeError(f"Downloaded asset from {url} has SHA-256 {digest}, "
                               f"expected {sha256}.")
        os.replace(tmp, dest)
        with open(_record_path(dest), "w", encoding="utf-8") as fh:
            fh.write(f"{digest} {size}\n")
    except Exception as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(
            f"Failed to download TTS asset from {url} to {dest}: {exc}. "
            "Check your connection, or pre-place the file at that path."
        ) from exc
