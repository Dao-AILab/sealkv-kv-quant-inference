"""``sealkv.bench.{k4v4,k4v2,k2v2}.make_args`` and ``gbytes`` consistency.

The random stores from ``make_args`` must match the kernel's shapes, dtypes and word counts,
and ``gbytes(B, S)`` must equal the bytes the tensors hold.

One test compares ``gbytes`` with a recorded kernel-grid file and is skipped when that file is
absent. Another compares against ``sealkv_vllm.backend.SealKVPool`` and is skipped when vLLM
cannot be imported.
"""
from __future__ import annotations

import os

import pytest
import torch

from sealkv.bench import k2v2 as bench_k2v2
from sealkv.bench import k4v2 as bench_k4v2
from sealkv.bench import k4v4 as bench_k4v4

pytestmark = pytest.mark.gpu

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (bench module, K-code words/token, V-code words/token)
_WIDTHS = {
    "k4v4": (bench_k4v4, 16, 16),
    "k4v2": (bench_k4v2, 16, 8),
    "k2v2": (bench_k2v2, 8, 8),
}


def _tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


@pytest.mark.parametrize("width", ["k4v4", "k4v2", "k2v2"])
@pytest.mark.parametrize("B,S", [(1, 4096), (8, 16384), (64, 32768)])
def test_make_args_layout_and_gbytes_are_consistent(width, B, S):
    mod, kword, vword = _WIDTHS[width]
    args = mod.make_args(B, S)
    HQ, HKV, HDIM = mod.HQ, mod.HKV, mod.HDIM
    HEAD, TAIL = mod.HEAD, mod.TAIL
    SM = S - HEAD - TAIL
    NBLK = SM // 16

    assert args["q"].shape == (B, HQ, HDIM) and args["q"].dtype == torch.bfloat16
    for name in ("kh", "vh"):
        assert args[name].shape == (B, HKV, HEAD, HDIM) and args[name].dtype == torch.bfloat16
    for name in ("kt", "vt"):
        assert args[name].shape == (B, HKV, TAIL, HDIM) and args[name].dtype == torch.bfloat16
    assert args["kc"].shape == (B, HKV, SM, kword) and args["kc"].dtype == torch.int32
    assert args["vc"].shape == (B, HKV, SM, vword) and args["vc"].dtype == torch.int32
    for name in ("ks", "vs"):
        assert args[name].shape == (B, HKV, SM) and args[name].dtype == torch.bfloat16
    assert args["mean"].shape == (B, HKV, NBLK, 36) and args["mean"].dtype == torch.int32
    for t in args.values():
        assert t.is_cuda and t.is_contiguous()

    # gbytes(B, S) must equal the sum of the bytes of every tensor the kernel reads for one
    # (b, h) times B*HKV -- computed here directly from the returned tensors, not re-derived
    # from the same formula gbytes() itself uses, so a formula typo cannot cancel out.
    read_bytes = sum(_tensor_bytes(args[name]) for name in
                     ("kh", "vh", "kt", "vt", "kc", "vc", "ks", "vs", "mean"))
    reported = mod.gbytes(B, S) * 1e9
    assert reported == pytest.approx(read_bytes, rel=1e-9), (
        f"{width} B={B} S={S}: gbytes() reports {reported:.0f} B, "
        f"the tensors actually total {read_bytes} B"
    )


def test_k4v4_gbytes_matches_known_value():
    """``gbytes(64, 32768) == 2.438529024`` GB for the K4V4 kernel profile."""
    assert bench_k4v4.gbytes(64, 32768) == pytest.approx(2.438529024, abs=1e-9)


@pytest.mark.parametrize("width", ["k4v4", "k4v2", "k2v2"])
@pytest.mark.parametrize("B,S", [(1, 4096), (8, 16384)])
def test_make_args_layout_matches_the_plugin_pool(width, B, S):
    """``make_args`` tensors must match the plugin pool's buffers in shape, dtype and layout
    for the same width, batch and context, so the kernel benchmark profiles the shapes the
    plugin serves. Skipped when vLLM is not importable.

    The pool allocates 32 extra trailing rows beyond the exposed middle, so only the exposed
    row count (``pool.SMexp == SM``) is compared exactly, and the pool's allocation must be
    at least as large as the bench builder's.
    """
    B_ = pytest.importorskip("sealkv_vllm.backend",
                             reason="needs vLLM importable")

    mod, kword, vword = _WIDTHS[width]
    args = mod.make_args(B, S)
    HQ, HKV, HDIM = mod.HQ, mod.HKV, mod.HDIM
    HEAD, TAIL = mod.HEAD, mod.TAIL
    SM = S - HEAD - TAIL

    saved_kbits, saved_vbits = os.environ.get("SEALKV_KBITS"), os.environ.get("SEALKV_VBITS")
    kbits, vbits = {"k4v4": (4, 4), "k4v2": (4, 2), "k2v2": (2, 2)}[width]
    os.environ["SEALKV_KBITS"], os.environ["SEALKV_VBITS"] = str(kbits), str(vbits)
    try:
        import importlib
        importlib.reload(B_)
        assert (B_.KBITS, B_.VBITS) == (kbits, vbits)
        # Built directly (not through SealKVImpl._ensure), so this pool never registers
        # itself in backend._POOL -- there is nothing for backend.release() to clean up, and
        # calling it here would also clear the real per-device caches (codebook, rotation
        # matrices) other tests in this session rely on. Python garbage-collects it normally.
        pool = B_.SealKVPool(1, B, S, HKV, HDIM, HQ, "cuda")
        assert pool.SMexp == SM, (width, B, S, pool.SMexp, SM)
        assert pool.SM >= SM
        b = pool.b
        for name, argname in (("sink_k", "kh"), ("sink_v", "vh"), ("ring_k", "kt"),
                              ("ring_v", "vt")):
            t = b[name][0, :B]
            assert t.shape == args[argname].shape and t.dtype == args[argname].dtype
        for name, argname, W in (("mid_kc", "kc", kword), ("mid_vc", "vc", vword)):
            t = b[name][0, :B, :, :SM]
            assert t.shape == args[argname].shape and t.dtype == args[argname].dtype
            assert t.shape[-1] == W
        for name, argname in (("mid_ks", "ks"), ("mid_vs", "vs")):
            t = b[name][0, :B, :, :SM]
            assert t.shape == args[argname].shape and t.dtype == args[argname].dtype
        t = b["mid_mean"][0, :B, :, : SM // 16]
        assert t.shape == args["mean"].shape and t.dtype == args["mean"].dtype
    finally:
        for name, saved in (("SEALKV_KBITS", saved_kbits), ("SEALKV_VBITS", saved_vbits)):
            if saved is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = saved
        importlib.reload(B_)
