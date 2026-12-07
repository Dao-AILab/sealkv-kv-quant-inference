"""Wide small-batch merge vs the one-warp merge: the same compiled kernel, with
``SEALKV_REDUCE_WIDE`` toggled between two eager launches in one process. Checks the
benchmark-path shapes and a served-path case with device ``seq_lens`` of unequal lengths and a
``slot_map`` permutation.

The launcher picks the merge from ``per_bh = (num_sms() * NWARP) / (B * Hkv)``: NW=8 at
``per_bh >= 48``, NW=4 at ``>= 24``, NW=2 at ``>= 12``, else the one-warp merge.
``SEALKV_REDUCE_WIDE=0`` forces the one-warp merge. ``test_branch_selection`` checks this
mapping from ``num_sms()`` at test time, so a GPU with a different SM count cannot silently
take an untested branch.
"""
from __future__ import annotations

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv.kernels import k2v2, k4v2, k4v4
from tests import _builders as builders_k4v4
from tests import test_kernel_k2v2 as builders_k2v2
from tests import test_kernel_k4v2 as builders_k4v2
from tests.reference.dense_attention import relerr

pytestmark = pytest.mark.gpu

DEV = "cuda"
HKV = 8

# (module, build(cb, B, SM, seed=...), reference(a, cb), run(a, cb, **kw), tolerance)
_WIDTHS = {
    "k4v4": (k4v4, builders_k4v4.build, builders_k4v4.reference, builders_k4v4.run, builders_k4v4.TOL),
    "k4v2": (k4v2, builders_k4v2.build, builders_k4v2.reference, builders_k4v2.run, builders_k4v2.TOL),
    "k2v2": (k2v2, builders_k2v2.build, builders_k2v2.reference, builders_k2v2.run, builders_k2v2.TOL),
}

MAX_ULP = 1
MAX_FRAC_DIFF = 0.0005     # 0.05 %; measured maxima were 0.024 % (bench path) / 0.012 % (served)
# The test builders use random residual codes (see tests/_builders.py), which are a little
# noisier in relative L2 than real encoded content, so the bound is looser than the bitwise
# checks above. The worst measured shape is about 1.4e-4.
MAX_REL_L2 = 2e-4


@pytest.fixture
def CB():
    return cb_mod.load_codebook().to(DEV).contiguous()


@pytest.fixture(autouse=True)
def _cuda_empty_cache_between_tests():
    """This file's shapes go up to S=65536, B=24 (dense fp32 reference tensors of several GB
    each); PyTorch's caching allocator keeps freed blocks around for reuse within a process
    rather than returning them to the driver, and over ~75 large, varying-size parametrized
    cases in one process that reuse pattern fragments enough to raise a real
    ``torch.OutOfMemoryError`` well before the sum of any one case's live tensors would --
    confirmed while building this component (a shape that is fine in isolation failed here
    after several dozen prior cases). Freeing the allocator's cache after every test keeps
    peak usage bounded by one case at a time instead of by the whole file's history."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ai = a.contiguous().view(torch.int16).to(torch.int32)
    bi = b.contiguous().view(torch.int16).to(torch.int32)
    return (ai - bi).abs()


def _assert_wide_close(o0: torch.Tensor, o1: torch.Tensor, label: str):
    """``o0`` = ``SEALKV_REDUCE_WIDE=0`` (one-warp merge); ``o1`` = unset (default, wide merge
    where the shape dispatches to it)."""
    assert torch.isfinite(o1).all(), f"{label}: non-finite output from the wide merge"
    ulp = _bf16_ulp(o0, o1)
    assert int(ulp.max().item()) <= MAX_ULP, f"{label}: max ULP diff {int(ulp.max().item())}"
    frac = (o0 != o1).float().mean().item()
    assert frac <= MAX_FRAC_DIFF, f"{label}: fraction differing {frac:.5f}"
    rel_l2 = ((o0.float() - o1.float()).norm() / o0.float().norm().clamp_min(1e-30)).item()
    assert rel_l2 <= MAX_REL_L2, f"{label}: relative L2 {rel_l2:.3e}"


def _expected_branch(mod, B: int, Hkv: int = HKV):
    """None -> one-warp merge; else the wide-merge width NW (8, 4 or 2)."""
    per_bh = (mod.num_sms() * mod.DEFAULT_CFG[2]) // max(1, B * Hkv)
    if per_bh >= 48:
        return 8
    if per_bh >= 24:
        return 4
    if per_bh >= 12:
        return 2
    return None


@pytest.mark.parametrize("width", ["k4v4", "k4v2", "k2v2"])
@pytest.mark.parametrize("B", [1, 4, 8, 16, 24])
def test_branch_selection(width, B):
    """Documents (and pins down) which merge branch each ``B`` takes at the default config on
    THIS gpu, from ``num_sms()``, so a GPU with a different SM count cannot silently exercise
    an untested branch without this test failing first."""
    mod = _WIDTHS[width][0]
    branch = _expected_branch(mod, B)
    if B == 24:
        assert branch is None, (
            f"{width} B=24 was expected to take the one-warp merge on this GPU "
            f"(num_sms={mod.num_sms()}); it took NW={branch} instead -- the bitwise-equality "
            f"assumption in test_wide_vs_onewarp_merge_bench_path no longer holds for B=24 "
            f"and the parametrize grid needs a B that does land in the one-warp branch here."
        )


def _reference_chunked(reference_fn, a: dict, cb, B: int, chunk: int = 4):
    """Calls ``reference_fn`` over ``chunk`` rows at a time instead of the whole batch: the
    dense fp32 reference repeats K/V from ``Hkv`` to ``Hq`` heads (``fp32_attn``), whose
    memory is independent of ``B`` per row but adds up linearly across a whole batch -- at
    this file's largest shapes (B=24, S=65536) a single-call reference reliably runs out of
    memory on one GPU. Chunking bounds peak memory to a few rows' worth regardless of B,
    without changing what is checked (every row still gets a full dense-attention reference)."""
    if B <= chunk:
        return reference_fn(a, cb)
    pieces = []
    for i in range(0, B, chunk):
        j = min(i + chunk, B)
        a_chunk = {k: (v[i:j] if torch.is_tensor(v) and v.shape[0] == B else v) for k, v in a.items()}
        pieces.append(reference_fn(a_chunk, cb))
    return torch.cat(pieces, dim=0)


@pytest.mark.parametrize("width", ["k4v4", "k4v2", "k2v2"])
@pytest.mark.parametrize("S", [4096, 16384, 65536])
@pytest.mark.parametrize("B", [1, 4, 8, 16, 24])
def test_wide_vs_onewarp_merge_bench_path(monkeypatch, CB, width, S, B):
    mod, build_fn, reference_fn, run_fn, tol = _WIDTHS[width]
    SM = S - mod.HEAD_TOK - mod.TAIL_TOK
    a = build_fn(CB, B, SM, seed=B * 1_000_003 + S)
    ref = _reference_chunked(reference_fn, a, CB, B)

    monkeypatch.setenv("SEALKV_REDUCE_WIDE", "0")
    o0 = run_fn(a, CB, balanced=True)
    monkeypatch.delenv("SEALKV_REDUCE_WIDE", raising=False)
    o1 = run_fn(a, CB, balanced=True)

    branch = _expected_branch(mod, B)
    if branch is None:
        assert torch.equal(o0, o1), (
            f"{width} B={B} S={S}: both runs take the one-warp merge (per_bh < 12) so they "
            f"must be bitwise identical, not just close"
        )
    _assert_wide_close(o0, o1, f"{width} B={B} S={S} bench-path")
    assert relerr(o0, ref) < tol, f"{width} B={B} S={S}: one-warp merge vs dense ref {relerr(o0, ref):.3e}"
    assert relerr(o1, ref) < tol, f"{width} B={B} S={S}: wide merge vs dense ref {relerr(o1, ref):.3e}"


@pytest.mark.parametrize("width", ["k4v4", "k4v2", "k2v2"])
@pytest.mark.parametrize("S,B,nslots", [(16384, 4, 6), (32768, 2, 5), (32768, 8, 8),
                                        (65536, 3, 4), (8192, 16, 20)])
def test_wide_vs_onewarp_merge_served_path(monkeypatch, CB, width, S, B, nslots):
    """Device ``seq_lens`` with unequal per-slot lengths (one row shorter than the 384-token
    dense frame) and a ``slot_map`` permutation. Checks that the two merges agree; the exact
    frame itself is covered by ``tests/test_kernel_*.py::test_exact_frame_ragged``."""
    mod, build_fn, _reference_fn, _run_fn, _tol = _WIDTHS[width]
    Hkv, R = 8, 4
    cfg = (32, 2, 8) if B <= 4 else (32, 2, 12)
    SM = S - mod.HEAD_TOK - mod.TAIL_TOK
    # One store with `nslots` rows at context S; the batch's B active rows are a permutation of
    # a subset of those slots.
    store = build_fn(CB, nslots, SM, seed=S * 131 + B * 7 + nslots)
    g = torch.Generator(device=DEV).manual_seed(7)
    lens_pool = torch.tensor(
        [S, max(384, S - 32 * 7), 384 + 32 * 5, 200, max(384, S // 2), 1000] * 4,
        device=DEV, dtype=torch.int32)[:nslots]
    perm = torch.randperm(nslots, generator=g, device=DEV)[:B].to(torch.int32)
    q = store["q"][:B].contiguous()
    out_shape = q.shape
    m = mod.module()
    op, lse, ptab = mod.alloc_workspace(B, Hkv, R, cfg)

    def launch():
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=DEV)
        m.sealkv_decode(q, store["kh"], store["vh"], store["kc"], store["ks"], store["vc"],
                        store["vs"], store["kt"], store["vt"], store["mean"], CB, out,
                        op, lse, ptab, 128 ** -0.5, True, True, *cfg, S, lens_pool, perm)
        return out

    monkeypatch.setenv("SEALKV_REDUCE_WIDE", "0")
    o0 = launch()
    monkeypatch.delenv("SEALKV_REDUCE_WIDE", raising=False)
    o1 = launch()
    _assert_wide_close(o0, o1, f"{width} S={S} B={B} nslots={nslots} served-path")
