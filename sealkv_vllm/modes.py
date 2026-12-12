"""Resolves the run mode into the environment variables that differ between the two modes.

The default mode enables the faster kernel paths: the wide small-batch merge, FA3 prompt
attention, the whole-layer fast prefill seal, batched decode rows and a cached host copy of
the prefill metadata. ``SEALKV_LEGACY_MODE=1`` (or ``--legacy-mode`` in the server wrapper)
switches all of them back to the reference paths. Their outputs agree within numerical
tolerance.

A variable you set explicitly always wins: ``resolve()`` only fills in variables that are
not already set, so ``SEALKV_LEGACY_MODE=1 SEALKV_FAST_SEAL=1`` keeps the fast seal on.
"""
from __future__ import annotations

import os

import torch
from typing import Dict

# name -> (default value, reference-mode value). Order matches the keys printed by resolve().
_VARS = {
    "SEALKV_REDUCE_WIDE": ("1", "0"),
    "SEALKV_PREFILL_ATTN": ("fa3", "sdpa"),
    "SEALKV_FAST_SEAL": ("1", "0"),
    "SEALKV_FAST_SEAL2": ("1", "0"),
    "SEALKV_DECROW_BATCH": ("1", "0"),
    "SEALKV_MD_HOST_CACHE": ("1", "0"),
}
# SEALKV_TRELLIS_BACKEND: reference mode uses the Triton encoder if it is installed. This
# release does not bundle it, so reference mode falls back to the bit-exact `cuda` backend.
_TRELLIS_DEFAULT = "auto"


def _vendored_triton_available() -> bool:
    from sealkv.trellis import _vendored_triton_available as _avail
    return _avail()


def resolve() -> Dict[str, str]:
    """Fills in each variable in ``_VARS`` and ``SEALKV_TRELLIS_BACKEND`` that is not already
    set, using the mode ``SEALKV_LEGACY_MODE`` selects (``0`` default, ``1`` reference).
    Writes the values to ``os.environ`` and returns them, keyed by field name.
    """
    legacy = os.environ.get("SEALKV_LEGACY_MODE", "0") == "1"
    resolved: Dict[str, str] = {"legacy_mode": "1" if legacy else "0"}
    for name, (default_v, legacy_v) in _VARS.items():
        want = legacy_v if legacy else default_v
        if torch.version.hip and name == "SEALKV_PREFILL_ATTN":
            want = "sdpa"
        if name not in os.environ:
            os.environ[name] = want
        resolved[_field_name(name)] = os.environ[name]
    tb_name = "SEALKV_TRELLIS_BACKEND"
    if tb_name not in os.environ:
        if legacy:
            os.environ[tb_name] = "hip" if torch.version.hip else "triton" if _vendored_triton_available() else "cuda"
            if os.environ[tb_name] == "cuda":
                print("sealkv_vllm.modes: the Triton trellis encoder is not bundled; using the "
                      "'cuda' backend. Decode-time stores are bitwise identical; only seal "
                      "timing can differ.")
        else:
            os.environ[tb_name] = _TRELLIS_DEFAULT
    resolved["trellis_backend"] = os.environ[tb_name]
    return resolved


def _field_name(env_name: str) -> str:
    return env_name[len("SEALKV_"):].lower()
