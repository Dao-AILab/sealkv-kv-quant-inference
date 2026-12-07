"""Re-exports :func:`sealkv.kernels._env.flag` as ``sealkv_vllm._env.flag``.

Parsing: unset means the caller's default; ``"1"``/``"true"``/``"yes"``/``"on"`` (any case)
mean on; ``""``/``"0"``/``"false"``/``"no"``/``"off"`` mean off; anything else raises
``ValueError``.
"""
from __future__ import annotations

from sealkv.kernels._env import flag

__all__ = ["flag"]
