"""Where engines find their model files: the verified model store first.

Resolution order for an engine model (Whisper, Kokoro):

1. The model store (``[models] store_dir``, env ``OPENVOX_MODELS_STORE_DIR``,
   default ``<cache>/models/store``), filled by ``openvox models import`` or
   ``openvox bundle install``. Files are checked against the manifest before
   use: sizes always, SHA-256 when ``verify_on_load`` or in sovereign mode.
2. Development policy only: the engine's own cache / download, as before.

In sovereign mode only the store is used; a missing model raises
``ModelNotProvisioned`` naming the command that provisions it.

``import_model`` builds a store entry from a model already present on this
machine (fetching it first when downloads are allowed), recording every
file's SHA-256; that entry can then be bundled for offline machines.
"""
from __future__ import annotations

import dataclasses
import glob
import os

from openvox.core.errors import ModelNotProvisioned

STORE_ENV = "OPENVOX_MODELS_STORE_DIR"
KOKORO_ID = "openvox.tts.kokoro.v1_0"
CHATTERBOX_ID = "openvox.clone.chatterbox.v1"
RESEMBLE_ID = "openvox.enhance.resemble.v1"
DTLN_ID = "openvox.aec.dtln.v1"


def whisper_id(alias: str) -> str:
    return f"openvox.stt.whisper.{alias}"


def store_root() -> str:
    from openvox._paths import cache_dir
    return os.environ.get(STORE_ENV) or cache_dir("models/store")


def default_store():
    from openvox.models.store import ModelStore
    return ModelStore(store_root())


def installed_path(model_id: str) -> str | None:
    """Directory of the verified installed model, or None when it is not
    in the store. Integrity failures raise (tampering is never ignored)."""
    root = store_root()
    if not os.path.isdir(os.path.join(root, model_id)):
        return None
    try:
        return default_store().resolve(model_id).path
    except ModelNotProvisioned:
        return None


def require_in_store(model_id: str, what: str) -> None:
    raise ModelNotProvisioned(
        f"sovereign policy loads models only from the verified store, and {what} "
        f"({model_id}) is not installed in {store_root()}. Install it with "
        f"'openvox bundle install <bundle>' (offline) or 'openvox models import {model_id}'.")


# ------------------------------------------------------------------ import

def _whisper_snapshot(alias: str, allow_fetch: bool) -> str:
    from openvox.models.manifest import get_builtin_manifest
    from openvox.stt.models import download_root
    repo = get_builtin_manifest(whisper_id(alias)).source["repo_id"]
    pattern = os.path.join(download_root(), "models--" + repo.replace("/", "--"), "snapshots", "*")
    snaps = [d for d in glob.glob(pattern) if os.path.isfile(os.path.join(d, "model.bin"))]
    if not snaps and allow_fetch:
        from faster_whisper.utils import download_model
        return download_model(repo, cache_dir=download_root())
    if not snaps:
        raise ModelNotProvisioned(f"Whisper {alias!r} is not cached on this machine "
                                  f"(looked in {os.path.dirname(pattern)})")
    return max(snaps, key=os.path.getmtime)


def _kokoro_dir(allow_fetch: bool) -> str:
    from openvox.tts import models as tts_models
    if allow_fetch:
        model_path, _ = tts_models.ensure_assets(use_store=False)
        return os.path.dirname(model_path)
    from openvox._paths import cache_dir
    d = cache_dir("tts/models")
    if not all(os.path.isfile(os.path.join(d, f)) for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin")):
        raise ModelNotProvisioned(f"Kokoro assets are not cached on this machine (looked in {d})")
    return d


def _hf_snapshot(repo: str, patterns, allow_fetch: bool) -> str:
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, allow_patterns=list(patterns), local_files_only=not allow_fetch)
    except Exception as exc:
        raise ModelNotProvisioned(f"{repo} is not cached on this machine ({type(exc).__name__}: {exc})")


def _chatterbox_dir(manifest, allow_fetch: bool) -> str:
    return _hf_snapshot(manifest.source["repo_id"], [f.path for f in manifest.files], allow_fetch)


def resemble_local_dir() -> str | None:
    """resemble-enhance's own checkout (made by its downloader), if complete."""
    try:
        from importlib.util import find_spec
        spec = find_spec("resemble_enhance")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    d = os.path.join(list(spec.submodule_search_locations)[0], "model_repo", "enhancer_stage2")
    ok = os.path.isfile(os.path.join(d, "hparams.yaml")) and os.path.isfile(
        os.path.join(d, "ds", "G", "default", "mp_rank_00_model_states.pt"))
    return d if ok else None


def _resemble_dir(manifest, allow_fetch: bool) -> str:
    local = resemble_local_dir()
    if local:
        return local
    sub = manifest.source["subdir"]
    snap = _hf_snapshot(manifest.source["repo_id"], [f"{sub}/*", f"{sub}/**"], allow_fetch)
    return os.path.join(snap, sub)


def _dtln_dir(allow_fetch: bool) -> str:
    from openvox.audio.duplex.dtln import cache_model_dir
    d = cache_model_dir()
    if not os.path.isfile(os.path.join(d, "dtln_aec_128_1.tflite")):
        raise ModelNotProvisioned(f"DTLN-aec models are not on this machine (looked in {d})")
    return d


def import_model(model_id: str, *, store=None, allow_fetch: bool | None = None, pin: bool = True):
    """Copy a model from this machine's engine caches into the store, with
    every file's size and SHA-256 recorded in its manifest."""
    from openvox.core.policy import is_sovereign
    from openvox.models.manifest import ModelFile, get_builtin_manifest
    manifest = get_builtin_manifest(model_id)
    if manifest is None:
        raise ValueError(f"unknown model {model_id!r}; see 'openvox models catalog'")
    if allow_fetch is None:
        from openvox._paths import offline_mode
        allow_fetch = not (is_sovereign() or offline_mode())
    if model_id.startswith("openvox.stt.whisper."):
        src = _whisper_snapshot(model_id.rsplit(".", 1)[1], allow_fetch)
    elif model_id == KOKORO_ID:
        src = _kokoro_dir(allow_fetch)
    elif model_id == CHATTERBOX_ID:
        src = _chatterbox_dir(manifest, allow_fetch)
    elif model_id == RESEMBLE_ID:
        src = _resemble_dir(manifest, allow_fetch)
    elif model_id == DTLN_ID:
        src = _dtln_dir(allow_fetch)
    else:
        raise ValueError(f"importing {model_id!r} is not supported (Silero VAD ships inside its "
                         f"pip package)")
    if manifest.files:
        names = [f.path for f in manifest.files]
    else:
        names = sorted(n for n in os.listdir(src) if os.path.isfile(os.path.join(src, n)))
    files = tuple(ModelFile(path=n) for n in names)       # hashes are computed by install
    store = store if store is not None else default_store()
    return store.install(dataclasses.replace(manifest, files=files), source_dir=src, pin=pin)
