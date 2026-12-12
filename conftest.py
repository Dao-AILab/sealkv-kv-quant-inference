"""Root pytest configuration for the SealKV test suites.

It declares the markers (cpu, gpu, vllm, live, slow, heavy), skips GPU tests when no sm_90 device is visible, skips
vLLM tests when vLLM 0.16 cannot be imported, deselects heavy tests unless ``--heavy`` is given, and, when
``SEALKV_TEST_TIER`` is set (``scripts/run_tests.sh`` sets it), ignores the test modules that the tier cannot even
import on a machine without GPUs or vLLM.

Nothing here touches a GPU at import or collection time: the device probe runs only when a gpu, vllm or live test
is about to run, and its result is cached.
"""
from __future__ import annotations

import functools
import importlib.util
import os

import pytest

MARKERS = {
    "radeon": "also exercised on ROCm gfx1201",
    "hopper": "requires the NVIDIA kernel or its exact floating-point digest",
    "cpu": "runs without a GPU and without NVIDIA libraries",
    "gpu": "needs one H100 (sm_90a) and nvcc 12.8",
    "vllm": "needs vLLM 0.16 importable, and a GPU unless marked vllm(gpu=False)",
    "live": "starts a vLLM engine with real model weights",
    "slow": "runs longer than 10 minutes",
    "heavy": "long or large-model run (Qwen3-8B or larger, full benchmark, re-measurement); "
             "deselected unless pytest is given --heavy",
}

# Test modules each tier must not collect (paths relative to this file). pytest imports every collected module before
# it applies -m, so a module that imports vLLM or builds a CUDA extension at import time would break collection on a
# machine without them; the release's test modules avoid such imports, and these lists are the second guard.
_NOT_CPU = ["tests/live/*", "tests/tools/*", "tests/test_plugin_*.py", "tests/test_fast_seal.py",
            "tests/test_serve_dryrun.py"]
TIER_IGNORES = {
    "cpu": _NOT_CPU,
    "gpu": _NOT_CPU + ["tests/hf/*"],
    "plugin": ["tests/live/*", "tests/tools/*", "tests/hf/*"],
    "serve-dryrun": ["tests/live/*", "tests/tools/*", "tests/hf/*"],
    "hf": _NOT_CPU,
    "live-small": ["tests/tools/*", "tests/hf/*"],
    "live-8b": ["tests/tools/*", "tests/hf/*"],
    "heavy": ["tests/tools/*"],
}

_tier = os.environ.get("SEALKV_TEST_TIER", "").strip()
if _tier and _tier not in TIER_IGNORES:
    raise pytest.UsageError(f"SEALKV_TEST_TIER={_tier!r} is not one of {sorted(TIER_IGNORES)}")
collect_ignore_glob = list(TIER_IGNORES.get(_tier, ["tests/tools/*"]))


def pytest_addoption(parser):
    parser.addoption("--heavy", action="store_true", default=False,
                     help="also run tests marked heavy (long or large-model runs; see tests/README.md)")


def pytest_configure(config):
    for name, text in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {text}")


@functools.lru_cache(maxsize=None)
def _sm90_reason() -> str | None:
    """None if an sm_90 device is visible, else the reason to skip."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return "CUDA_VISIBLE_DEVICES is empty"
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on the machine
        return f"torch not importable ({exc.__class__.__name__})"
    try:
        if not torch.cuda.is_available():
            return "no CUDA device visible"
        caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:  # pragma: no cover
        return f"CUDA probe failed ({exc.__class__.__name__}: {exc})"
    if os.environ.get("SEALKV_TEST_ALLOW_SM103") == "1" and any(c == (10, 3) for c in caps):
        return None   # Blackwell B300 (sm_103): run the GPU tier there too
    if not any(c == (9, 0) for c in caps):
        return f"no sm_90 device (found compute capabilities {caps})"
    return None


@functools.lru_cache(maxsize=None)
def _vllm_reason() -> str | None:
    try:
        spec = importlib.util.find_spec("vllm")
    except Exception as exc:  # pragma: no cover
        return f"vllm lookup failed ({exc.__class__.__name__})"
    return None if spec is not None else "vllm is not installed"


def pytest_collection_modifyitems(config, items):
    run_heavy = config.getoption("--heavy")
    keep, dropped = [], []
    for item in items:
        (keep if run_heavy or item.get_closest_marker("heavy") is None else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep
    if os.environ.get("SEALKV_LIST_HEAVY") == "1":
        for item in items:
            m = item.get_closest_marker("heavy")
            if m is not None:
                cmd = m.kwargs.get("cmd", "")
                runtime = m.kwargs.get("runtime", "")
                print(f"HEAVY {item.nodeid}" + (f" | cmd: {cmd}" if cmd else "") +
                      (f" | measured runtime: {runtime}" if runtime else ""))


def pytest_runtest_setup(item):
    vllm_mark = item.get_closest_marker("vllm")
    if vllm_mark is not None or item.get_closest_marker("live") is not None:
        reason = _vllm_reason()
        if reason:
            pytest.skip(reason)
    needs_gpu = (item.get_closest_marker("gpu") is not None or item.get_closest_marker("live") is not None or
                 (vllm_mark is not None and vllm_mark.kwargs.get("gpu", True)))
    if needs_gpu and item.get_closest_marker("radeon"):
        import torch
        if torch.version.hip and torch.cuda.is_available():
            arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
            if arch == "gfx1201":
                if item.get_closest_marker("hopper"):
                    pytest.skip("Hopper configuration or floating-point digest")
                return
    if needs_gpu:
        reason = _sm90_reason()
        if reason:
            pytest.skip(f"needs an sm_90 GPU: {reason}")
