import contextlib
import importlib.util
import logging
import multiprocessing
import os
import sys
import threading

import numpy as np

from openvox.enhance.backend import EnhanceBackend
from openvox.enhance.config import EnhanceConfig
from openvox.tts.backend import TTSResult

log = logging.getLogger(__name__)


def _resolve_device(requested: str, cuda_available: bool) -> str:
    if requested in ("cuda", "auto") and cuda_available:
        return "cuda"
    return "cpu"


_DEEPSPEED_STUBS = ("deepspeed", "deepspeed.accelerator", "deepspeed.runtime",
                    "deepspeed.runtime.engine", "deepspeed.runtime.utils")
_PATH_COMPAT_LOCK = threading.RLock()


def _install_shims() -> None:
    """Make resemble-enhance's inference importable without its bad pins.

    Executed inside the isolated enhancement worker process when
    ``config.isolated=True`` so host ``sys.modules`` is untouched."""
    from unittest.mock import MagicMock

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    if "deepspeed" in sys.modules:
        return
    try:
        real = importlib.util.find_spec("deepspeed") is not None
    except (ImportError, ValueError):
        real = False
    if real:
        return
    log.debug("deepspeed not installed; stubbing it for resemble-enhance inference.")
    for name in _DEEPSPEED_STUBS:
        sys.modules.setdefault(name, MagicMock())


@contextlib.contextmanager
def _posix_path_compat():
    """Windows only, and only for the duration of a resemble-enhance call:
    map PosixPath -> WindowsPath so the checkpoint's pickled PosixPath can be
    loaded. Restored afterwards."""
    if os.name != "nt":
        yield
        return
    import pathlib
    with _PATH_COMPAT_LOCK:
        original = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        try:
            yield
        finally:
            pathlib.PosixPath = original


def _numpy2_compat() -> None:
    """resemble-enhance 0.0.1 calls ``float(scipy.optimize.fsolve(...))``,
    which returns a 1-element array; NumPy 2 refuses ``float()`` on that.
    Give only that module an fsolve that returns a 0-d array (the library
    itself and the global scipy are left untouched)."""
    import types

    import scipy.optimize
    from resemble_enhance.enhancer.lcfm import cfm
    if getattr(cfm, "_openvox_np2", False):
        return

    def fsolve(*args, **kwargs):
        return np.asarray(scipy.optimize.fsolve(*args, **kwargs)).reshape(-1)[0]

    cfm.scipy = types.SimpleNamespace(optimize=types.SimpleNamespace(fsolve=fsolve))
    cfm._openvox_np2 = True


def _worker_main(conn, cfg_dict: dict) -> None:
    """Entry point for the spawned enhancement child process."""
    try:
        cfg = EnhanceConfig(**cfg_dict, isolated=False) if "isolated" not in cfg_dict else EnhanceConfig(
            **{**cfg_dict, "isolated": False}
        )
        backend = ResembleEnhanceBackend(cfg)
        while True:
            msg = conn.recv()
            if msg is None:
                break
            audio, sr = msg
            try:
                res = backend.enhance_in_process(audio, sr)
                conn.send(("ok", res.audio, res.sample_rate))
            except Exception as exc:
                conn.send(("err", f"{type(exc).__name__}: {exc}"))
    except BaseException as exc:
        with contextlib.suppress(Exception):
            conn.send(("err", f"{type(exc).__name__}: {exc}"))
    finally:
        with contextlib.suppress(Exception):
            conn.close()


class ResembleEnhanceBackend(EnhanceBackend):
    def __init__(self, config: EnhanceConfig | None = None) -> None:
        self._cfg = config or EnhanceConfig()
        self._device = None
        self._enhance = None
        self._denoise = None
        self._proc = None
        self._conn = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._device is not None:
            return
        _install_shims()
        from openvox._paths import apply_offline_env
        apply_offline_env()
        import torch
        with _posix_path_compat():
            from resemble_enhance.enhancer.inference import denoise, enhance
        _numpy2_compat()

        # Give resemble-enhance its model directory: with none it runs
        # "git pull" against Hugging Face on every new process (network!).
        from pathlib import Path

        from openvox.core.policy import is_sovereign
        from openvox.models.local import RESEMBLE_ID, installed_path, require_in_store, resemble_local_dir
        stored = installed_path(RESEMBLE_ID)
        if stored is None and is_sovereign():
            require_in_store(RESEMBLE_ID, "the resemble-enhance model")
        local = stored or resemble_local_dir()
        self._run_dir = Path(local) if local else None   # None: first-time download
        self._torch = torch
        self._enhance = enhance
        self._denoise = denoise
        self._device = _resolve_device(self._cfg.device, torch.cuda.is_available())
        if self._cfg.device == "cuda" and self._device != "cuda":
            log.info("CUDA is not available to torch; enhancing on CPU (slower).")

    def _ensure_worker(self):
        if self._proc is not None and self._proc.is_alive():
            return self._conn
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        import dataclasses
        cfg_dict = dataclasses.asdict(self._cfg)
        proc = ctx.Process(target=_worker_main, args=(child_conn, cfg_dict), daemon=True)
        proc.start()
        child_conn.close()
        self._proc = proc
        self._conn = parent_conn
        return self._conn

    def enhance_in_process(self, audio: np.ndarray, sample_rate: int) -> TTSResult:
        self._ensure_loaded()
        dwav = self._torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        with _posix_path_compat():
            if self._cfg.denoise_only:
                wav, new_sr = self._denoise(dwav, sample_rate, self._device, run_dir=self._run_dir)
            else:
                wav, new_sr = self._enhance(
                    dwav, sample_rate, self._device,
                    nfe=self._cfg.nfe, solver=self._cfg.solver,
                    lambd=self._cfg.lambd, tau=self._cfg.tau, run_dir=self._run_dir)
        out = wav.detach().cpu().numpy().astype(np.float32)
        if out.ndim != 1:
            out = out.reshape(-1)
        if not np.all(np.isfinite(out)):
            raise RuntimeError("speech enhancement produced non-finite samples")
        return TTSResult(audio=out, sample_rate=int(new_sr))

    def enhance(self, audio: np.ndarray, sample_rate: int) -> TTSResult:
        if not getattr(self._cfg, "isolated", True):
            return self.enhance_in_process(audio, sample_rate)
        with self._lock:
            conn = self._ensure_worker()
            try:
                conn.send((np.ascontiguousarray(audio, dtype=np.float32), int(sample_rate)))
                reply = conn.recv()
            except (EOFError, OSError) as exc:      # the worker died (crash, OOM, killed)
                proc, self._proc, self._conn = self._proc, None, None
                with contextlib.suppress(Exception):
                    conn.close()
                with contextlib.suppress(Exception):
                    proc.join(timeout=1.0)
                code = getattr(proc, "exitcode", None)
                raise RuntimeError(f"enhancement worker exited (code {code}); "
                                   f"the next call starts a new one") from exc
            if reply[0] == "err":
                raise RuntimeError(f"enhancement worker failed: {reply[1]}")
            _, out_audio, out_sr = reply
            return TTSResult(audio=out_audio, sample_rate=int(out_sr))

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    self._conn.send(None)
                with contextlib.suppress(Exception):
                    self._conn.close()
                self._conn = None
            if self._proc is not None:
                self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                self._proc = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
