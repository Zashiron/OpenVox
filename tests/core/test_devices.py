import pytest

from openvox.core.devices import GPUInfo, choose_compute_type, estimate_whisper_mb

CPU = {"float32", "int8", "int16", "int8_float32"}
CUDA = {"float32", "int8", "int8_float32", "int8_float16", "float16"}
BIG = GPUInfo("big", (8, 9), 24000, 22000)
SMALL = GPUInfo("small", (7, 5), 4096, 1500)
OLD = GPUInfo("pascal", (6, 1), 8192, 7000)


def pick(device, requested="auto", **kw):
    kw.setdefault("supported", CPU if device == "cpu" else CUDA)
    kw.setdefault("tuned", False)
    if device == "cuda":
        kw.setdefault("gpu", BIG)
    return choose_compute_type(device, requested, **kw)


def test_cpu_prefers_int8_and_rejects_gpu_only_types():
    assert pick("cpu").compute_type == "int8"
    c = pick("cpu", "float16")
    assert c.compute_type == "int8" and "not supported on CPU" in c.reason


def test_gpu_prefers_float16_for_speed():
    assert pick("cuda", model="large-v3").compute_type == "float16"


def test_big_gpu_uses_float32_for_accuracy_goal():
    c = pick("cuda", model="large-v3", goal="accuracy")
    assert c.compute_type == "float32" and "accuracy" in c.reason


def test_accuracy_goal_falls_back_when_float32_does_not_fit():
    c = pick("cuda", model="large-v3", goal="accuracy", gpu=GPUInfo("mid", (8, 6), 8192, 6000))
    assert c.compute_type == "float16"
    assert "float32 needs" in c.reason


def test_low_gpu_memory_uses_int8_weights():
    c = pick("cuda", model="large-v3", gpu=SMALL)
    assert c.compute_type == "int8_float16" and "free" in c.reason
    assert pick("cuda", model="base", gpu=SMALL).compute_type == "float16"   # small model fits


def test_old_gpu_without_fast_fp16_avoids_float16():
    assert pick("cuda", model="base", gpu=OLD).compute_type in ("int8_float32", "float32")


def test_explicit_supported_request_is_honoured():
    c = pick("cuda", "int8_float16", model="tiny")
    assert c.compute_type == "int8_float16" and c.reason == "int8_float16 requested"


def test_balanced_goal_never_quantizes_weights():
    assert pick("cuda", model="base", goal="balanced").compute_type == "float16"
    assert pick("cpu", goal="balanced").compute_type == "float32"
    assert pick("cuda", model="base", goal="balanced", gpu=OLD).compute_type == "float32"


def test_measurement_beats_heuristics_within_the_goal():
    tuned = {"best": "float32", "results": {"float32": {"median_ms": 184.0}}}
    c = pick("cuda", model="base", tuned=tuned)
    assert c.compute_type == "float32" and "measured fastest" in c.reason
    # a measured int8 winner must not leak into the unquantized goal
    q = {"best": "int8_float32", "results": {}}
    assert pick("cuda", model="base", goal="balanced", tuned=q).compute_type == "float16"
    # an explicit request still wins over measurements
    assert pick("cuda", "float16", model="base", tuned=tuned).compute_type == "float16"


def test_tuning_cache_round_trip(tmp_path, monkeypatch):
    from openvox.core import devices
    monkeypatch.setenv("OPENVOX_CACHE_DIR", str(tmp_path))
    gpu = GPUInfo("TestGPU", (7, 5), 4096, 4000)
    assert devices.lookup_tuned("cuda", "base", "speed", gpu) is None
    devices.save_tuning(devices.tuning_key("cuda", "base", "speed", gpu),
                        {"best": "int8_float32", "results": {}})
    assert devices.lookup_tuned("cuda", "base", "speed", gpu)["best"] == "int8_float32"
    assert devices.lookup_tuned("cuda", "base", "balanced", gpu) is None       # per goal
    other = GPUInfo("OtherGPU", (8, 9), 24000, 22000)
    assert devices.lookup_tuned("cuda", "base", "speed", other) is None        # per GPU
    c = choose_compute_type("cuda", model="base", supported=CUDA, gpu=gpu)
    assert c.compute_type == "int8_float32"


def test_unknown_goal_is_rejected():
    with pytest.raises(ValueError):
        pick("cpu", goal="fastest")


def test_memory_estimate_scales_with_precision():
    assert estimate_whisper_mb("large-v3", "int8_float16") < estimate_whisper_mb("large-v3", "float16") \
        < estimate_whisper_mb("large-v3", "float32")
