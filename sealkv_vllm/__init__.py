"""SealKV vLLM 0.16 plugin: rotated bf16 sink/ring plus a sealed (quantized) middle, decoded by
the fused ``sealkv.kernels`` CUDA kernels through a custom vLLM attention backend.

Call :func:`install` before constructing ``vllm.LLM(...)`` so vLLM accepts
``--kv-cache-dtype sealkv``. A second call is a no-op.
"""
from __future__ import annotations

import os

from . import _env  # noqa: F401  (re-exported for callers: sealkv_vllm._env.flag)

_REQUIRED_VLLM = "0.16.0"
_INSTALLED = False


def install() -> dict:
    """Applies the vLLM patches, registers the backend, and resolves the run mode (default, or
    ``SEALKV_LEGACY_MODE=1``). Returns the resolved mode dict (see
    :func:`sealkv_vllm.modes.resolve`) and prints it as one line. Raises if the installed vLLM
    is not exactly 0.16.0, or if ``VLLM_USE_V2_MODEL_RUNNER`` is ``"1"``."""
    global _INSTALLED
    import vllm
    if vllm.__version__ != _REQUIRED_VLLM:
        raise RuntimeError(
            f"sealkv_vllm: installed vLLM is {vllm.__version__!r}, but the plugin patches "
            f"private vLLM internals (see sealkv_vllm.patch) that are only verified on exactly "
            f"{_REQUIRED_VLLM!r}; install vLLM {_REQUIRED_VLLM}.")
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1":
        raise RuntimeError(
            "sealkv_vllm: VLLM_USE_V2_MODEL_RUNNER=1 is set, but the plugin only supports the "
            "V1 model runner. Unset it; the plugin sets it to 0 itself.")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"

    from sealkv.kernels._env import check_reduce_wide
    check_reduce_wide()

    from . import modes
    resolved = modes.resolve()

    from . import patch, backend
    patch.apply_sealkv_patches()
    backend.register()
    _INSTALLED = True

    print("sealkv_vllm.install: mode=" + ("legacy" if resolved["legacy_mode"] == "1" else "default")
          + " " + " ".join(f"{k}={v}" for k, v in resolved.items() if k != "legacy_mode"))
    return resolved


def installed() -> bool:
    return _INSTALLED
