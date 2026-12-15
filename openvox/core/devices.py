"""Device and numeric-precision selection (spec section 9.4, DeviceManager).

CPUs and GPUs want different precisions:

* **CPU**: int8 is usually fastest. Weights are quantized and CTranslate2 uses
  integer GEMM kernels (measured on a laptop CPU with Whisper ``base``:
  1.05 s int8 vs 2.9 s float32 for a 5 s utterance). float16 is not
  supported on CPU at all.
* **CUDA GPU**: float16 runs on tensor cores and is the fast path (goal
  ``"speed"``, the default). With goal ``"accuracy"`` float32 is chosen
  whenever the model fits in free GPU memory, which suits large cards where
  memory and throughput are not the constraint.
  int8_float16 (int8 weights, fp16 activations) roughly halves weight memory,
  which matters for large models on small cards. float32 is the fallback for
  GPUs without fast fp16 (compute capability < 7.0).

:func:`choose_compute_type` makes that choice from what the runtime reports
the device supports (``ctranslate2.get_supported_compute_types``), the GPU's
compute capability and free memory, and the model's size. Every decision
carries a human-readable ``reason``, which engines put in their health
reports, so a fallback is never silent.
"""
from __future__ import annotations

import functools
import logging
import shutil
import subprocess
from dataclasses import dataclass

log = logging.getLogger(__name__)

# Preference order per device: first supported entry wins.
_CUDA_PREFERENCE = ("float16", "int8_float16", "bfloat16", "int8_bfloat16", "int8_float32",
                    "float32", "int8")
_CUDA_LOW_MEMORY = ("int8_float16", "int8_bfloat16", "int8_float32", "int8", "float16", "float32")
_CUDA_NO_FAST_FP16 = ("int8_float32", "float32", "int8")      # compute capability < 7.0
_CPU_PREFERENCE = ("int8", "int8_float32", "float32")

_GPU_ONLY = {"float16", "int8_float16", "bfloat16", "int8_bfloat16"}

# Approximate parameter counts (millions) of the Whisper checkpoints OpenVox
# knows, for the memory check. Unknown models are treated as large.
WHISPER_PARAMS_M = {"tiny": 39, "base": 74, "small": 244, "medium": 769,
                    "distil-large-v3": 756, "large-v3": 1550, "large-v2": 1550,
                    "turbo": 809, "large-v3-turbo": 809}


@dataclass(frozen=True)
class GPUInfo:
    name: str
    compute_capability: tuple[int, int] | None
    total_mb: int | None
    free_mb: int | None


@dataclass(frozen=True)
class PrecisionChoice:
    device: str            # "cpu" or "cuda"
    compute_type: str
    reason: str


# ------------------------------------------------------------------ probing

def cuda_device_count() -> int:
    """CUDA devices CTranslate2 (the Whisper runtime) can use; 0 if none."""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def supported_compute_types(device: str) -> set[str] | None:
    """What CTranslate2 reports for ``device``; None when it cannot say."""
    try:
        import ctranslate2
        return set(ctranslate2.get_supported_compute_types(device))
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _nvidia_smi() -> GPUInfo | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,compute_cap,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
    except Exception:
        return None
    line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return None
    try:
        major, minor = (int(x) for x in parts[1].split("."))
        cc = (major, minor)
    except ValueError:
        cc = None

    def num(x):
        try:
            return int(float(x))
        except ValueError:
            return None
    return GPUInfo(parts[0], cc, num(parts[2]), num(parts[3]))


def gpu_info(refresh: bool = False) -> GPUInfo | None:
    """First GPU's name, compute capability and memory (None if unknown).

    Uses torch when it was built with CUDA, otherwise ``nvidia-smi``."""
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            return GPUInfo(torch.cuda.get_device_name(0),
                           tuple(torch.cuda.get_device_capability(0)),
                           total // 2**20, free // 2**20)
    except Exception:
        pass
    if refresh:
        _nvidia_smi.cache_clear()
    return _nvidia_smi()


# ------------------------------------------------------------------ choosing

def resolve_device(requested: str | None) -> str:
    """``"auto"``/None -> ``"cuda"`` when a usable GPU exists, else ``"cpu"``."""
    req = (requested or "auto").lower()
    if req == "auto":
        return "cuda" if cuda_device_count() > 0 else "cpu"
    if req not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu', 'cuda' or 'auto', got {requested!r}")
    return req


def resolve_torch_device(requested: str | None) -> str:
    """``"auto"`` -> ``"cuda"`` when PyTorch can use a GPU, else ``"cpu"``."""
    req = (requested or "auto").lower()
    if req != "auto":
        return req
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def estimate_whisper_mb(model: str, compute_type: str) -> int:
    """Rough GPU memory need: weights at the given precision plus ~60% for
    activations, beam search and the CUDA context."""
    params_m = WHISPER_PARAMS_M.get(str(model).split("/")[-1].replace("faster-whisper-", ""), 1550)
    bytes_per = 1 if compute_type.startswith("int8") else (4 if compute_type == "float32" else 2)
    return int(params_m * bytes_per * 1.6) + 300


GOALS = ("speed", "balanced", "accuracy")
_FLOAT_TYPES = ("float16", "bfloat16", "float32")          # no int8 weight quantization


def goal_candidates(device: str, goal: str, supported: set[str] | None) -> list[str]:
    """Compute types a goal allows on a device, before memory filtering.

    * speed    - anything the device supports, quantized weights included;
    * balanced - full-width float weights only (float16 / bfloat16 / float32);
    * accuracy - float32 only.
    """
    if goal not in GOALS:
        raise ValueError(f"precision goal must be one of {GOALS}, got {goal!r}")
    if supported is None:
        supported = {"int8", "int8_float32", "float32"} if device == "cpu" else \
            {"float16", "int8_float16", "int8_float32", "float32"}
    if goal == "accuracy":
        allowed = ("float32",)
    elif goal == "balanced":
        allowed = _FLOAT_TYPES
    else:
        allowed = (_CUDA_PREFERENCE if device == "cuda" else _CPU_PREFERENCE) + ("int16",)
    return [ct for ct in allowed if ct in supported]


# ------------------------------------------------------------------ tuning cache

def _tuning_path() -> str:
    import os
    from openvox._paths import cache_dir
    return os.path.join(cache_dir("devices"), "precision.json")


def device_signature(device: str, gpu: GPUInfo | None = None) -> str:
    """Identifies the hardware a measurement is valid for."""
    import platform
    if device == "cuda":
        g = gpu or gpu_info()
        return f"cuda:{g.name if g else 'unknown'}"
    return f"cpu:{platform.processor() or platform.machine()}"


def _runtime_version() -> str:
    try:
        import ctranslate2
        return ctranslate2.__version__
    except Exception:
        return "?"


def tuning_key(device: str, model: str, goal: str, gpu: GPUInfo | None = None) -> str:
    return f"{device_signature(device, gpu)}|ct2-{_runtime_version()}|{model}|{goal}"


def load_tuning() -> dict:
    import json
    try:
        with open(_tuning_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_tuning(key: str, entry: dict) -> None:
    import json
    import os
    import tempfile
    data = load_tuning()
    data[key] = entry
    path = _tuning_path()
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def lookup_tuned(device: str, model: str | None, goal: str,
                 gpu: GPUInfo | None = None) -> dict | None:
    if model is None:
        return None
    entry = load_tuning().get(tuning_key(device, model, goal, gpu))
    return entry if isinstance(entry, dict) and entry.get("best") else None


# ------------------------------------------------------------------ choice

def choose_compute_type(device: str, requested: str | None = "auto", *,
                        model: str | None = None, goal: str = "speed",
                        supported: set[str] | None = None,
                        gpu: GPUInfo | None = None,
                        tuned: dict | None | bool = None) -> PrecisionChoice:
    """Pick the compute type for ``model`` on ``device`` ("cpu" or "cuda").

    Order of authority:

    1. an explicit ``requested`` type the device supports;
    2. a measurement for this hardware, runtime version, model and goal
       (from :func:`openvox.stt.engine.tune.tune_whisper` / ``openvox tune``),
       because the fastest precision differs between GPUs - on a laptop
       Turing GPU float16 measured 2.5x *slower* than float32;
    3. heuristics: device support, compute capability, free memory and goal.

    ``supported``, ``gpu`` and ``tuned`` default to live probes / the tuning
    cache and are parameters so the policy can be tested without hardware.
    Pass ``tuned=False`` to ignore measurements.
    """
    req = (requested or "auto").lower()
    goal_candidates(device, goal, None)                # validates goal
    if supported is None:
        supported = supported_compute_types(device)
    if device == "cuda" and gpu is None:
        gpu = gpu_info()
    candidates = goal_candidates(device, goal, supported)

    def ok(ct: str) -> bool:
        if supported is not None:
            return ct in supported
        return device == "cuda" or ct not in _GPU_ONLY      # no probe: static rule

    def first(order) -> str:
        for ct in order:
            if ok(ct):
                return ct
        return "float32" if device == "cuda" else "int8"

    note = ""
    if req not in ("auto", "default"):
        if ok(req):
            return PrecisionChoice(device, req, f"{req} requested")
        if device == "cpu":
            ct = first(_CPU_PREFERENCE)
            return PrecisionChoice(device, ct, f"{req} is not supported on CPU; using {ct}")
        note = f"{req} is not supported on this GPU; "

    if tuned is None:
        tuned = lookup_tuned(device, model, goal, gpu)
    if isinstance(tuned, dict) and ok(tuned["best"]) and tuned["best"] in candidates:
        ms = tuned.get("results", {}).get(tuned["best"], {}).get("median_ms")
        return PrecisionChoice(device, tuned["best"], note + f"{tuned['best']}: measured fastest "
                               f"for the {goal} goal on this machine"
                               + (f" ({ms} ms)" if ms is not None else ""))

    free = gpu.free_mb if (device == "cuda" and gpu is not None) else None

    def fits(ct: str) -> bool:
        return model is None or free is None or estimate_whisper_mb(model, ct) <= free

    if goal in ("accuracy", "balanced") and device == "cpu":
        ct = first(("float32",))
        return PrecisionChoice(device, ct, note + f"{ct}: {goal} goal on CPU "
                               "(int8 is typically 1.3-3x faster)")
    if goal == "accuracy":
        if ok("float32") and fits("float32"):
            return PrecisionChoice(device, "float32", note + "float32: accuracy goal"
                                   + (f", ~{estimate_whisper_mb(model, 'float32')} MB of {free} MB free"
                                      if model and free else ""))
        if model is not None and free is not None:
            note += (f"float32 needs ~{estimate_whisper_mb(model, 'float32')} MB but {free} MB "
                     "is free; ")

    if device == "cpu":
        ct = first(_CPU_PREFERENCE)
        return PrecisionChoice(device, ct, note + f"{ct}: fastest supported precision on CPU")

    cc = gpu.compute_capability if gpu else None
    if cc is not None and cc < (7, 0):
        order = ("float32",) if goal == "balanced" else _CUDA_NO_FAST_FP16
        ct = first(order)
        return PrecisionChoice(device, ct, note + f"{ct}: GPU compute capability "
                               f"{cc[0]}.{cc[1]} has no fast float16")
    if goal == "balanced":
        order = [ct for ct in ("float16", "bfloat16", "float32") if fits(ct)] or ["float16"]
        ct = first(order)
        return PrecisionChoice(device, ct, note + f"{ct}: unquantized; run `openvox tune` to "
                               "measure which float type is fastest on this GPU")
    if not fits("float16"):
        ct = first(_CUDA_LOW_MEMORY)
        return PrecisionChoice(device, ct, note + f"{ct}: float16 needs "
                               f"~{estimate_whisper_mb(model, 'float16')} MB but only "
                               f"{free} MB of GPU memory is free")
    ct = first(_CUDA_PREFERENCE)
    return PrecisionChoice(device, ct, note + f"{ct}: usually fastest on GPUs (unmeasured here; "
                           "run `openvox tune`)")
