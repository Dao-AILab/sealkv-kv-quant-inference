"""Spec strings and arm names for the simulated quantizer.

Spec grammar::

    sealkv:k{K}v{V}[,T={T}][,L={L}][,sink={P}][,window={W}][,block={B}]
           [,mean=fp32|int4|nvfp4|nvfp8|bf16][,rot=rht|none]

Defaults: ``T=128, L=10, sink=128, window=256, block=16, mean=fp32, rot=rht``. K and V may use
different bit widths. ``mean`` is the format the block mean is stored in before it is
subtracted; ``fp32`` is the default. ``rot=none`` disables the Hadamard rotation.

:func:`legacy_to_sim_spec` reads spec strings from earlier runs and converts them to this
grammar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

from .quantizer import FP16Identity, SimConfig, TrellisQuantizer, get_rotation

_MEAN_FORMATS = ("fp32", "int4", "nvfp4", "nvfp8", "bf16")
_ROT_MODES = ("rht", "none")

_GRAMMAR_RE = re.compile(
    r"^sealkv:k(?P<K>\d+)v(?P<V>\d+)(?P<rest>(?:,[a-zA-Z_]+=[^,]+)*)$"
)


@dataclass(frozen=True)
class SimSpec:
    """A fully resolved configuration for the simulated quantizer."""

    K: int
    V: int
    T: int = 128
    L: int = 10
    sink: int = 128
    window: int = 256
    block: int = 16
    mean: str = "fp32"
    rot: str = "rht"

    def __post_init__(self):
        if self.mean not in _MEAN_FORMATS:
            raise ValueError(f"mean must be one of {_MEAN_FORMATS}, got {self.mean!r}")
        if self.rot not in _ROT_MODES:
            raise ValueError(f"rot must be one of {_ROT_MODES}, got {self.rot!r}")
        if self.window % self.block != 0:
            raise ValueError(f"window ({self.window}) must be a multiple of block ({self.block})")
        if self.sink % self.block != 0:
            raise ValueError(f"sink ({self.sink}) must be a multiple of block ({self.block})")

    def to_string(self) -> str:
        """The canonical spec string (round trips through :func:`parse`)."""
        defaults = SimSpec(K=self.K, V=self.V)
        parts = [f"sealkv:k{self.K}v{self.V}"]
        for field_name in ("T", "L", "sink", "window", "block", "mean", "rot"):
            val = getattr(self, field_name)
            if val != getattr(defaults, field_name):
                parts.append(f"{field_name}={val}")
        return ",".join(parts) if len(parts) == 1 else parts[0] + "," + ",".join(parts[1:])


_ARM_NAMES = {
    "bf16": None,
    "k4v4": SimSpec(K=4, V=4),
    "k4v2": SimSpec(K=4, V=2),
    "k3v3": SimSpec(K=3, V=3),
    "k2v2": SimSpec(K=2, V=2),
}


def arm_spec(name: str) -> Optional[SimSpec]:
    """Human-readable arm name (``bf16``, ``k4v4``, ``k4v2``, ``k3v3``, ``k2v2``) -> spec.
    ``bf16`` returns ``None`` (no quantizer installed)."""
    key = name.strip().lower()
    if key not in _ARM_NAMES:
        raise ValueError(f"unknown arm {name!r}; expected one of {sorted(_ARM_NAMES)}")
    return _ARM_NAMES[key]


def parse(spec: str) -> SimSpec:
    """Parse a spec string into a :class:`SimSpec`."""
    m = _GRAMMAR_RE.match(spec.strip())
    if not m:
        raise ValueError(
            f"not a sealkv: spec string: {spec!r}; expected "
            f"'sealkv:k{{K}}v{{V}}[,T=][,L=][,sink=][,window=][,block=][,mean=][,rot=]'"
        )
    kwargs = {"K": int(m.group("K")), "V": int(m.group("V"))}
    rest = m.group("rest")
    for kv in rest.split(","):
        if not kv:
            continue
        key, val = kv.split("=", 1)
        if key in ("T", "L", "sink", "window", "block"):
            kwargs[key] = int(val)
        elif key in ("mean", "rot"):
            kwargs[key] = val
        else:
            raise ValueError(f"unknown spec field {key!r} in {spec!r}")
    return SimSpec(**kwargs)


# --------------------------------------------------------------------------- legacy parser
# Prefix of the spec strings written by earlier runs.
_LEGACY_TAG = "cptc_" + "ad" + "visor" + "_qkv_rotated_basis_v3_"

_LEGACY_RE = re.compile(
    "^" + _LEGACY_TAG + r"(?P<rot_tag>baseline|signed)"
    r"(?:_l(?P<L>\d+)k(?P<K>\d+)t(?P<T>\d+))?"
    r"(?P<norot>_norot)?"
    r"_pertok"
    r"_stream(?P<flavor>bkmv|bkv|bk|bv)(?P<N>\d+)$"
)


def legacy_to_sim_spec(old_spec: str, v_bits: Optional[int] = None,
                      sink: int = 128, window: int = 256) -> SimSpec:
    """Convert a legacy spec string to the current grammar. The GPT-OSS variant uses ``T=64``.

    ``v_bits``, if given, overrides V's bit width (used for the K4V2 arm: K stays 4, V
    becomes 2). ``sink`` and ``window`` are not part of the legacy string, so the caller
    supplies them.

    Only the flavor that quantizes both K and V with a block mean (``streamBkv<N>``) is
    supported. Flavors that leave one side unquantized have no equivalent here and raise.
    """
    m = _LEGACY_RE.match(old_spec.strip().lower())
    if not m:
        raise ValueError(f"not a recognised legacy spec string: {old_spec!r}")
    flavor = m.group("flavor")
    if flavor != "bkv":
        raise ValueError(
            f"legacy spec {old_spec!r} has flavor {flavor!r}; the sealkv:k{{K}}v{{V}} "
            f"grammar only represents 'streamBkv<N>' (block-mean on both K and V, "
            f"quantized both sides) -- the only flavor any shipped SealKV arm uses. "
            f"'streamB'/'streamBk'/'streamBv' leave a side unquantized or unmeaned, and "
            f"'streamBkmv' means K only; none has a representation in this grammar."
        )
    # The ``_l{L}k{K}t{T}`` group is optional and its three fields are missing together.
    # The defaults match ``SimSpec``'s defaults.
    L = int(m.group("L")) if m.group("L") else 10
    K = int(m.group("K")) if m.group("K") else 4
    T = int(m.group("T")) if m.group("T") else 128
    V = int(v_bits) if v_bits is not None else K
    block = int(m.group("N"))
    rot = "none" if m.group("norot") else "rht"
    return SimSpec(K=K, V=V, T=T, L=L, sink=sink, window=window, block=block,
                  mean="fp32", rot=rot)


_KVGRID_RE = re.compile(r"^CPTC_K(?P<K>\d)V(?P<V>\d)_full_(?P<mean>nvfp4|nvfp8|bf16)$")


def legacy_kvgrid_to_sim_spec(name: str) -> SimSpec:
    """Map a KV-grid preset name (for example ``CPTC_K3V2_full_nvfp4``) to a :class:`SimSpec`.
    ``"full"`` means RHT, block mean, and sink 128."""
    m = _KVGRID_RE.match(name.strip())
    if not m:
        raise ValueError(f"not a recognised kvgrid preset name: {name!r}")
    return SimSpec(K=int(m.group("K")), V=int(m.group("V")), T=128, L=10,
                  sink=128, window=256, block=16, mean=m.group("mean"), rot="rht")


# ------------------------------------------------------------------ quantizer construction
def build_kv_quantizer_pair(spec: SimSpec, head_dim: int) -> Tuple[TrellisQuantizer, TrellisQuantizer]:
    """Build the ``(k_quantizer, v_quantizer)`` pair for a resolved :class:`SimSpec`.

    K and V get separate :class:`TrellisQuantizer` instances (independent per-instance
    state), but both resolve the SAME rotation object (:func:`sealkv_hf.quantizer.get_rotation`
    memoises by ``(head_dim, seed, identity)``), so ``k_q.rotation is v_q.rotation``.
    """
    if head_dim % spec.T != 0:
        raise ValueError(f"spec T={spec.T} does not divide head_dim={head_dim}")
    identity = spec.rot == "none"
    cfg_k = SimConfig(L=spec.L, K=spec.K, T=spec.T, seed=0)
    cfg_v = SimConfig(L=spec.L, K=spec.V, T=spec.T, seed=0)
    k_q = TrellisQuantizer(cfg_k, head_dim=head_dim, identity_rotation=identity)
    v_q = TrellisQuantizer(cfg_v, head_dim=head_dim, identity_rotation=identity)
    assert k_q.rotation is v_q.rotation
    return k_q, v_q
