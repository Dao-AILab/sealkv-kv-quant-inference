"""Pure-Python environment-variable helpers shared by the kernel loaders, the build helper
and the vLLM plugin.

Nothing here imports ``torch``, so importing this module never touches a GPU: it is safe to
call at import time from any of the three release packages.
"""
from __future__ import annotations

import os

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


def flag(name: str, default: bool) -> bool:
    """Parses an on/off environment variable, case-insensitively. Unset means ``default``;
    ``""``, ``"0"``, ``"false"``, ``"no"`` and ``"off"`` mean off; ``"1"``, ``"true"``, ``"yes"``
    and ``"on"`` mean on. Any other value raises ``ValueError``, since a plain truthiness check
    would read ``"0"`` as on.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    low = raw.strip().lower()
    if low in _TRUE:
        return True
    if low in _FALSE:
        return False
    raise ValueError(
        f"{name}={raw!r} is not a recognized on/off value; use one of {sorted(_TRUE)!r} for "
        f"on, or one of {sorted(_FALSE)!r} for off (case-insensitive)."
    )


def check_reduce_wide() -> None:
    """Rejects any ``SEALKV_REDUCE_WIDE`` value other than unset, ``"0"`` or ``"1"``.

    The ``.cu`` launchers read this variable with ``std::atoi``, which turns values such as
    ``"true"`` or ``""`` into 0 and disables the wide merge without an error. This check runs
    before each launch. A captured CUDA graph keeps the branch chosen at capture time.
    """
    raw = os.environ.get("SEALKV_REDUCE_WIDE")
    if raw is not None and raw not in ("0", "1"):
        raise ValueError(
            f"SEALKV_REDUCE_WIDE={raw!r} is not unset, '0' or '1'. The C++ launcher reads "
            f"this variable with std::atoi, which would silently treat {raw!r} as OFF "
            f"(the wide merge disabled) instead of raising -- set it to '0' or '1', or leave "
            f"it unset to use the default (on)."
        )
