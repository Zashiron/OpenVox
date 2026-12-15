"""Reference-counted model manager with LRU eviction and serialized inference queues."""
from __future__ import annotations

import concurrent.futures
import contextlib
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from openvox.core.audit import AuditLog, default_audit_log
from openvox.core.cancel import CancelToken
from openvox.core.errors import ModelError
from openvox.models.manifest import get_builtin_manifest
from openvox.models.store import ModelStore

RESIDENCIES = ("lazy", "eager", "pinned")


class _InferenceQueue:
    """Single-worker FIFO executor so a model with mutable state is never raced."""

    def __init__(self, name: str) -> None:
        self._q: queue.Queue = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"openvox-model-{name}")
        self._thread.start()

    def submit(self, fn: Callable[..., Any], *args: Any,
               cancel: CancelToken | None = None, **kwargs: Any) -> Any:
        if cancel is not None:
            cancel.raise_if_cancelled()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._q.put((fut, fn, args, kwargs, cancel))
        return fut.result()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            fut, fn, args, kwargs, cancel = item
            try:
                if cancel is not None:
                    cancel.raise_if_cancelled()
                res = fn(*args, **kwargs)
                if not fut.done():
                    fut.set_result(res)
            except BaseException as exc:
                if not fut.done():
                    fut.set_exception(exc)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


@dataclass
class _ResidentEntry:
    key: tuple[str, str, str]
    model_id: str
    version: str
    device: str
    instance: Any
    worker: _InferenceQueue
    residency: str
    estimated_mb: int
    load_ms: float
    refcount: int = 0
    last_used: float = 0.0
    unloader: Callable[[Any], None] | None = None


class ModelHandle:
    """Reference-counted handle to a managed model instance."""

    def __init__(self, manager: "ModelManager", entry: _ResidentEntry) -> None:
        self._manager = manager
        self._entry = entry
        self._released = False

    @property
    def model_id(self) -> str:
        return self._entry.model_id

    @property
    def version(self) -> str:
        return self._entry.version

    @property
    def device(self) -> str:
        return self._entry.device

    @property
    def instance(self) -> Any:
        return self._entry.instance

    def infer(self, fn: Callable[..., Any], *args: Any,
              cancel: CancelToken | None = None, **kwargs: Any) -> Any:
        """Run ``fn(model_instance, *args, **kwargs)`` on the model's serialized worker."""
        if self._released:
            raise ModelError("cannot infer on a released ModelHandle")
        self._entry.last_used = time.monotonic()
        return self._entry.worker.submit(fn, self._entry.instance, *args, cancel=cancel, **kwargs)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._manager._release(self._entry)

    def __enter__(self) -> "ModelHandle":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class ModelManager:
    """Manages model loading, ref-counting, LRU eviction, warm-up, and per-model queues."""

    def __init__(self, store: ModelStore | None = None, *,
                 max_memory_mb: int | None = None,
                 events=None, session_id: str | None = None,
                 audit: AuditLog | None = None) -> None:
        self.store = store or ModelStore()
        self.max_memory_mb = max_memory_mb
        self._events = events
        self._session_id = session_id
        self._audit = audit
        self._lock = threading.RLock()
        self._resident: OrderedDict[tuple[str, str, str], _ResidentEntry] = OrderedDict()
        self._loaders: dict[str, Callable[..., Any]] = {}
        self._evictions = 0

    def register_loader(self, model_id: str, loader: Callable[..., Any]) -> None:
        with self._lock:
            self._loaders[model_id] = loader

    def acquire(self, model_id: str, *, version: str | None = None,
                device: str = "auto", residency: str = "lazy",
                loader: Callable[[str, str | None], Any] | None = None,
                warmup: Callable[[Any], None] | None = None,
                unloader: Callable[[Any], None] | None = None,
                estimated_mb: int | None = None) -> ModelHandle:
        if residency not in RESIDENCIES:
            raise ValueError(f"residency must be one of {RESIDENCIES}, got {residency!r}")

        installed = None
        if loader is None:
            with self._lock:
                loader = self._loaders.get(model_id)
        try:
            installed = self.store.resolve(model_id, version)
            resolved_ver = installed.manifest.version
            est_mb = estimated_mb if estimated_mb is not None else installed.manifest.estimated_mb
            model_path = installed.path
        except Exception:
            if loader is None:
                raise
            resolved_ver = version or "default"
            bm = get_builtin_manifest(model_id)
            est_mb = estimated_mb if estimated_mb is not None else (bm.estimated_mb if bm else 256)
            model_path = None

        key = (model_id, resolved_ver, device)
        with self._lock:
            entry = self._resident.get(key)
            if entry is not None:
                entry.refcount += 1
                entry.last_used = time.monotonic()
                if residency == "pinned":
                    entry.residency = "pinned"
                self._resident.move_to_end(key)
                return ModelHandle(self, entry)

            self._evict_for(est_mb)

        if loader is None:
            raise ModelError(f"no loader registered for {model_id!r}")

        t0 = time.monotonic()
        instance = loader(device, model_path)
        if warmup is not None:
            warmup(instance)
        load_ms = round((time.monotonic() - t0) * 1000.0, 2)

        with self._lock:
            entry = self._resident.get(key)
            if entry is None:
                entry = _ResidentEntry(
                    key=key,
                    model_id=model_id,
                    version=resolved_ver,
                    device=device,
                    instance=instance,
                    worker=_InferenceQueue(f"{model_id}-{device}"),
                    residency=residency,
                    estimated_mb=est_mb,
                    load_ms=load_ms,
                    refcount=1,
                    last_used=time.monotonic(),
                    unloader=unloader,
                )
                self._resident[key] = entry
            else:
                if unloader is not None:
                    with contextlib.suppress(Exception):
                        unloader(instance)
                entry.refcount += 1
                entry.last_used = time.monotonic()
                self._resident.move_to_end(key)
        (self._audit or default_audit_log()).record(
            "model.load", model_id=model_id, version=resolved_ver,
            device=device, load_ms=load_ms, estimated_mb=est_mb,
        )
        return ModelHandle(self, entry)

    def _release(self, entry: _ResidentEntry) -> None:
        with self._lock:
            entry.refcount = max(0, entry.refcount - 1)
            entry.last_used = time.monotonic()
            if entry.key in self._resident:
                self._resident.move_to_end(entry.key)

    def _evict_for(self, incoming_mb: int) -> None:
        if self.max_memory_mb is None:
            return
        used = sum(e.estimated_mb for e in self._resident.values())
        if used + incoming_mb <= self.max_memory_mb:
            return
        for k, e in list(self._resident.items()):
            if used + incoming_mb <= self.max_memory_mb:
                break
            if e.refcount == 0 and e.residency != "pinned":
                self._unload_entry(k, e)
                used -= e.estimated_mb
                self._evictions += 1

    def _unload_entry(self, key: tuple[str, str, str], entry: _ResidentEntry) -> None:
        self._resident.pop(key, None)
        entry.worker.close()
        if entry.unloader is not None:
            with contextlib.suppress(Exception):
                entry.unloader(entry.instance)

    def unload(self, model_id: str, *, force: bool = False) -> int:
        with self._lock:
            removed = 0
            for k, e in list(self._resident.items()):
                if e.model_id == model_id and (force or e.refcount == 0):
                    self._unload_entry(k, e)
                    removed += 1
            return removed

    def close(self) -> None:
        with self._lock:
            for k, e in list(self._resident.items()):
                self._unload_entry(k, e)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "resident": [
                    {
                        "model_id": e.model_id,
                        "version": e.version,
                        "device": e.device,
                        "residency": e.residency,
                        "refcount": e.refcount,
                        "estimated_mb": e.estimated_mb,
                        "load_ms": e.load_ms,
                    }
                    for e in self._resident.values()
                ],
                "total_estimated_mb": sum(e.estimated_mb for e in self._resident.values()),
                "max_memory_mb": self.max_memory_mb,
                "evictions": self._evictions,
            }
