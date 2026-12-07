"""Named KL-divergence arms, grouped into the presets ``run_kld.py`` accepts.

- ``widths``: SealKV at 2, K3V3, 4 and 6 bits with an NVFP4 block mean, plus the exact
  served codec at 4 bits.
- ``kvgrid``: the asymmetric K != V widths in {2, 3, 4} (NVFP4 mean, RHT, sink 128).
- ``components``: {CPTC, INT} codebook x {RHT, no rotation} x {2, 4} bits, block mean kept in FP32.
- ``meanprec``: block-mean storage format (FP32, NVFP8, NVFP4) at 2/4/6 bits, plus the exact
  served codec at 4 bits.
- ``exact``: the exact served codec alone (``sealkv.codec``), K = V = 4.

Each arm builds a ``(quant_block_fn, rotation)`` pair for ``harness.install_swbms_streaming``;
``bits`` is the arm's storage cost in bits per value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Tuple

import torch

from sealkv_hf.ablation_codecs import bits_per_value, int_block_rotated
from sealkv_hf.block_codec import _cptc_block_rotated
from sealkv_hf.quantizer import get_rotation
from sealkv_hf.spec import SimSpec, build_kv_quantizer_pair, legacy_kvgrid_to_sim_spec

HEAD_DIM = 128
SINK = 128
WINDOW = 256
BLOCK = 16

BuildFn = Callable[[], Tuple[Callable, object]]


@dataclass(frozen=True)
class Arm:
    name: str
    preset: str
    bits: float
    build: BuildFn
    note: str = ""

    def instantiate(self):
        """Build ``(quant_block_fn, rotation)``; deferred so importing this module stays cheap."""
        return self.build()


# ------------------------------------------------------------------------------- CPTC / INT
def _cptc_symmetric(K: int, mean_fmt: str, rot: str = "rht"):
    """K = V = bits, RHT + block mean in the given storage format."""
    def build():
        spec = SimSpec(K=K, V=K, sink=SINK, window=WINDOW, block=BLOCK, mean=mean_fmt, rot=rot)
        k_q, v_q = build_kv_quantizer_pair(spec, head_dim=HEAD_DIM)

        def fn(block: torch.Tensor, role: str, layer_idx: int = 0) -> torch.Tensor:
            q = k_q if role == "K" else v_q
            return _cptc_block_rotated(q, block, block_mean=True, mean_fmt=mean_fmt)

        return fn, k_q.rotation
    return build


def _cptc_kvgrid(name: str):
    def build():
        spec = legacy_kvgrid_to_sim_spec(name)
        k_q, v_q = build_kv_quantizer_pair(spec, head_dim=HEAD_DIM)

        def fn(block: torch.Tensor, role: str, layer_idx: int = 0) -> torch.Tensor:
            q = k_q if role == "K" else v_q
            return _cptc_block_rotated(q, block, block_mean=True, mean_fmt=spec.mean)

        return fn, k_q.rotation
    return build


def _int_symmetric(bits: int, rot: str):
    def build():
        rotation = get_rotation(head_dim=HEAD_DIM, seed=0, identity=(rot == "none"))

        def fn(block: torch.Tensor, role: str, layer_idx: int = 0) -> torch.Tensor:
            return int_block_rotated(block, block_mean=True, bits=bits)

        return fn, rotation
    return build


def _cptc_components(bits: int, rot: str):
    def build():
        spec = SimSpec(K=bits, V=bits, sink=SINK, window=WINDOW, block=BLOCK, mean="fp32", rot=rot)
        k_q, v_q = build_kv_quantizer_pair(spec, head_dim=HEAD_DIM)

        def fn(block: torch.Tensor, role: str, layer_idx: int = 0) -> torch.Tensor:
            q = k_q if role == "K" else v_q
            return _cptc_block_rotated(q, block, block_mean=True, mean_fmt="fp32")

        return fn, k_q.rotation
    return build


# ------------------------------------------------------------------------------- exact codec
def _exact_k4():
    """The served codec (``sealkv.codec.seal_blocks`` / ``dequant_blocks``): INT4 block mean and
    K = 4 CPTC residual codes, applied the same way to K and V."""
    def build():
        from sealkv import codec
        from sealkv.codebook import load_codebook
        cb = load_codebook()
        rotation = get_rotation(head_dim=HEAD_DIM, seed=0, identity=False)

        def fn(block: torch.Tensor, role: str, layer_idx: int = 0) -> torch.Tensor:
            B_, H_, Bt, d = block.shape
            assert Bt == BLOCK and d == HEAD_DIM, tuple(block.shape)
            x = block.reshape(B_, H_, 1, Bt, d)
            cb_dev = cb.to(block.device)
            s = codec.seal_blocks(x, cb_dev)
            x_hat = codec.dequant_blocks(s["codes"], s["scale"], s["u"], s["mus"], cb_dev)
            return x_hat.reshape(B_, H_, Bt, d).to(block.dtype)

        return fn, rotation
    return build


EXACT_EFF_BITS_K4 = 4.0 + 16 / 128 + (128 * 4 + 16) / (16 * 128)   # 4.383


# ------------------------------------------------------------------------------------ presets
def _widths_arms() -> list[Arm]:
    return [
        Arm("CPTC_K2V2_full_nvfp4", "widths",
            bits_per_value(2, block_mean=True, mean_fmt="nvfp4"), _cptc_symmetric(2, "nvfp4"),
            "2 bits"),
        Arm("CPTC_K3V3_full_nvfp4", "widths",
            bits_per_value(3, block_mean=True, mean_fmt="nvfp4"), _cptc_kvgrid("CPTC_K3V3_full_nvfp4"),
            "K3V3"),
        Arm("CPTC_K4V4_full_nvfp4", "widths",
            bits_per_value(4, block_mean=True, mean_fmt="nvfp4"), _cptc_symmetric(4, "nvfp4"),
            "4 bits"),
        Arm("CPTC_K6V6_full_nvfp4", "widths",
            bits_per_value(6, block_mean=True, mean_fmt="nvfp4"), _cptc_symmetric(6, "nvfp4"),
            "6 bits"),
        Arm("sealkv_exact_k4", "widths", EXACT_EFF_BITS_K4, _exact_k4(),
            "exact served codec"),
    ]


_KVGRID_NAMES = [
    # (2,4) and (4,2) first: both roles use a width the CUDA encoder handles, so --first-only stays fast.
    "CPTC_K2V4_full_nvfp4", "CPTC_K4V2_full_nvfp4",
    "CPTC_K2V3_full_nvfp4", "CPTC_K3V2_full_nvfp4", "CPTC_K3V3_full_nvfp4",
    "CPTC_K3V4_full_nvfp4", "CPTC_K4V3_full_nvfp4",
]
assert sorted(_KVGRID_NAMES) == sorted(
    f"CPTC_K{k}V{v}_full_nvfp4" for k in (2, 3, 4) for v in (2, 3, 4) if not (k == v and k in (2, 4))
), "_KVGRID_NAMES must list exactly the seven (2,2)/(4,4)-excluded kvgrid cells"


_KVGRID_NAME_RE = re.compile(r"^CPTC_K(\d)V(\d)_full_nvfp4$")


def _kvgrid_arms() -> list[Arm]:
    out = []
    for name in _KVGRID_NAMES:
        k, v = (int(x) for x in _KVGRID_NAME_RE.match(name).groups())
        bits = (k + v) / 2 + 0.125 + 4.5 / 16
        out.append(Arm(name, "kvgrid", bits, _cptc_kvgrid(name), f"K{k}V{v}"))
    return out


def _components_arms() -> list[Arm]:
    out = []
    for bits in (2, 4):
        for rot, tag in (("none", "noRHT"), ("rht", "RHT")):
            out.append(Arm(f"CPTC_K{bits}V{bits}_{tag}_fp32mean",
                          "components", bits + 1.125, _cptc_components(bits, rot),
                          f"CPTC K={bits}, {tag}"))
            out.append(Arm(f"INT{bits}_{tag}_fp32mean",
                          "components", bits + 1.125, _int_symmetric(bits, rot),
                          f"INT K={bits}, {tag}"))
    return out


def _meanprec_arms() -> list[Arm]:
    out = []
    for fmt in ("nvfp4", "nvfp8"):
        for bits in (2, 4, 6):
            name = f"CPTC_K{bits}V{bits}_full_{fmt}"
            out.append(Arm(name, "meanprec", bits_per_value(bits, block_mean=True, mean_fmt=fmt),
                          _cptc_symmetric(bits, fmt), f"K={bits}, mean={fmt}"))
    # Block mean kept in FP32 (no mean-quantization error).
    for bits in (2, 4, 6):
        out.append(Arm(f"CPTC_K{bits}V{bits}_RHT_fp32mean", "meanprec", bits + 1.125, _cptc_components(bits, "rht"),
                      f"K={bits}, mean=fp32"))
    out.append(Arm("sealkv_exact_k4", "meanprec", EXACT_EFF_BITS_K4, _exact_k4(),
                   "exact served codec (INT4 mean)"))
    return out


def _exact_arms() -> list[Arm]:
    return [Arm("sealkv_exact_k4", "exact", EXACT_EFF_BITS_K4, _exact_k4(),
               "exact served codec")]


PRESETS = {
    "widths": _widths_arms,
    "kvgrid": _kvgrid_arms,
    "components": _components_arms,
    "meanprec": _meanprec_arms,
    "exact": _exact_arms,
}


def arms_for(preset: str) -> list[Arm]:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    return PRESETS[preset]()


def arm_names(preset: str) -> list[str]:
    return [a.name for a in arms_for(preset)]
