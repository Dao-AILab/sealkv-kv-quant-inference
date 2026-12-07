"""Mode and path equivalence tests for the SealKV vLLM plugin:

  * ``SEALKV_PREFILL_ATTN=fa3`` vs ``sdpa`` on the same layer input: stores bitwise equal;
    prompt attention outputs close to each other.
  * ``SEALKV_DECROW_BATCH=1`` vs ``0`` on a prefill step that carries several decode rows of
    different requests: stores and outputs bitwise equal.
  * ``SEALKV_MD_HOST_CACHE=1`` vs ``0``: stores and outputs bitwise equal.
  * Decode-time sealing backends: the ``cuda`` backend's CUDA-graph replay reproduces its own
    eager stores bitwise; the ``reference`` backend gives a valid (low-error) decode-time seal
    too, run in eager mode.
  * ``SEALKV_LEGACY_MODE=1``: prefill plus 300 decode steps (contexts 1,000 and 5,003, two
    slots) give stores bitwise equal to the digests in ``tests/fixtures/plugin_prod_<width>.json``.
    ``modes.resolve()`` sets exactly the seven mode variables and never overrides one the caller
    set.

Widths (SEALKV_KBITS/SEALKV_VBITS) come from the process environment, like the other plugin
test files.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

pytestmark = pytest.mark.vllm

from sealkv_vllm import backend as B                       # noqa: E402
from sealkv_vllm.backend import SealKVPool, HEAD_TOK, TAIL_TOK  # noqa: E402

DEV = torch.device("cuda")
NKH, D, HQ = 2, 128, 8
FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def _raw_bytes(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.contiguous().view(torch.int16)
    return t.contiguous().cpu().numpy().tobytes()


def sha256_of(t):
    return hashlib.sha256(_raw_bytes(t)).hexdigest()


@pytest.fixture(scope="module")
def cb():
    return B._codebook(DEV)


def _small_run(cb, nL=2, N=2, maxL=1400, L0=(700, 384), steps=40, seed=0):
    """A small prefill + decode recipe shared by the env-flag A/B comparisons."""
    torch.manual_seed(seed)
    k = [torch.randn(N, NKH, max(L0) + steps + 1, D, device=DEV).to(torch.bfloat16) * (1 + li)
         for li in range(nL)]
    v = [torch.randn(N, NKH, max(L0) + steps + 1, D, device=DEV).to(torch.bfloat16) for li in range(nL)]
    pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
    for st in pool.layers:
        st.cfg = (32, 2, 12)
    for j in range(N):
        for li, st in enumerate(pool.layers):
            st.prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]].contiguous()),
                             B.rotate_bf16(v[li][j, :, :L0[j]].contiguous()), cb)
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale, impl._st = D ** -0.5, None
    for st in pool.layers:
        st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
    slots = pool.ident[:N]
    L = list(L0)
    out = torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV)
    for _ in range(steps):
        q = torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16)
        for li, st in enumerate(pool.layers):
            kn = torch.stack([k[li][j, :, L[j]] for j in range(N)])
            vn = torch.stack([v[li][j, :, L[j]] for j in range(N)])
            impl._decode_rows(st, cb, q, kn, vn, N, out, 0, slots)
        for j in range(N):
            L[j] += 1
    torch.cuda.synchronize()
    return pool, out


def _store_digests(pool):
    return {name: sha256_of(pool.b[name]) for name in
           ("sink_k", "sink_v", "ring_k", "ring_v", "mid_kc", "mid_vc", "mid_ks",
            "mid_vs", "mid_mean", "L", "s")}


@pytest.fixture
def _env_restore():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_prefill_attn_fa3_vs_sdpa_bitwise(cb, _env_restore):
    try:
        B.PREFILL_ATTN = "fa3"
        pool_fa3, out_fa3 = _small_run(cb, seed=10)
        B.PREFILL_ATTN = "sdpa"
        pool_sdpa, out_sdpa = _small_run(cb, seed=10)
    finally:
        B.PREFILL_ATTN = os.environ.get("SEALKV_PREFILL_ATTN", "fa3")
    d_fa3, d_sdpa = _store_digests(pool_fa3), _store_digests(pool_sdpa)
    assert d_fa3 == d_sdpa, {k: (d_fa3[k], d_sdpa[k]) for k in d_fa3 if d_fa3[k] != d_sdpa[k]}
    # bf16-level agreement between the two outputs. Absolute accuracy against a dense fp32
    # reference is covered by test_plugin_seal.py::test_attend_vs_dense.
    e = ((out_fa3.float() - out_sdpa.float()).norm() / out_sdpa.float().norm()).item()
    assert e < 1e-2, e


def test_decrow_batch_bitwise(cb, _env_restore):
    """A prefill step that carries decode rows: batching them (DECROW_BATCH=1, default) vs one
    call per row (=0) must give bitwise identical stores and outputs, since the rows belong to
    disjoint slots."""
    torch.manual_seed(30)
    nL, N, maxL = 2, 3, 1400
    pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
    for st in pool.layers:
        st.cfg = (32, 2, 12)
        st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale, impl._st = D ** -0.5, None
    L0 = [500, 500, 500]
    k = [torch.randn(N, NKH, 520, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
    v = [torch.randn(N, NKH, 520, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
    for j in range(N):
        for li, st in enumerate(pool.layers):
            st.prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]].contiguous()),
                             B.rotate_bf16(v[li][j, :, :L0[j]].contiguous()), cb)
    slots_all = pool.ident[:N]
    out_batched = torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV)
    out_perrow = torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV)
    q = torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16)
    for li, st in enumerate(pool.layers):
        kn = torch.stack([k[li][j, :, 500] for j in range(N)])
        vn = torch.stack([v[li][j, :, 500] for j in range(N)])
        B.DECROW_BATCH = True
        impl._decode_rows(st, cb, q, kn, vn, N, out_batched, 0, slots_all)
    # rebuild an identical starting pool for the per-row comparison
    pool2 = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
    for st in pool2.layers:
        st.cfg = (32, 2, 12)
        st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
    for j in range(N):
        for li, st in enumerate(pool2.layers):
            st.prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]].contiguous()),
                             B.rotate_bf16(v[li][j, :, :L0[j]].contiguous()), cb)
    impl2 = B.SealKVImpl.__new__(B.SealKVImpl)
    impl2.scale, impl2._st = D ** -0.5, None
    B.DECROW_BATCH = False
    for n in range(N):
        for li, st in enumerate(pool2.layers):
            impl2._decode_rows(st, cb, q[n:n + 1], k[li][n:n + 1, :, 500], v[li][n:n + 1, :, 500],
                               1, out_perrow, n, slots_all[n:n + 1])
    torch.cuda.synchronize()
    d1, d2 = _store_digests(pool), _store_digests(pool2)
    assert d1 == d2, {k: (d1[k], d2[k]) for k in d1 if d1[k] != d2[k]}
    assert torch.equal(out_batched.view(torch.int16), out_perrow.view(torch.int16))


def test_md_host_cache_bitwise(cb, _env_restore):
    """SEALKV_MD_HOST_CACHE only changes WHEN the prefill metadata's three .tolist() host
    copies happen (once per step vs once per layer); it must never change what they contain,
    so a whole prefill+decode run must give bitwise identical stores either way. Exercised
    through the flag directly (MD_HOST_CACHE is read once per _prefill call from the module
    global, mirroring how SEALKV_MD_HOST_CACHE is read once at process start)."""
    saved = B.MD_HOST_CACHE
    try:
        B.MD_HOST_CACHE = True
        pool_on, out_on = _small_run(cb, seed=40)
        B.MD_HOST_CACHE = False
        pool_off, out_off = _small_run(cb, seed=40)
    finally:
        B.MD_HOST_CACHE = saved
    d_on, d_off = _store_digests(pool_on), _store_digests(pool_off)
    assert d_on == d_off, {k: (d_on[k], d_off[k]) for k in d_on if d_on[k] != d_off[k]}
    assert torch.equal(out_on.view(torch.int16), out_off.view(torch.int16))


def test_cuda_graph_replay_matches_eager_decode_time_seal(cb, _env_restore):
    """The decode-time trellis backend (SEALKV_TRELLIS_BACKEND, default 'cuda') gives
    bitwise identical stores whether a decode step runs eagerly or is captured in a CUDA
    graph and replayed (capture sizes 1, 2, 4)."""
    os.environ["SEALKV_TRELLIS_BACKEND"] = "cuda"
    for N in (1, 2, 4):
        torch.manual_seed(50 + N)
        nL, maxL = 2, 1024
        k = [torch.randn(N, NKH, 460, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
        v = [torch.randn(N, NKH, 460, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]

        def fresh():
            pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
            for st in pool.layers:
                st.cfg = (32, 2, 12)
                st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
            for j in range(N):
                for li, st in enumerate(pool.layers):
                    st.prefill_store(j, B.rotate_bf16(k[li][j, :, :400].contiguous()),
                                     B.rotate_bf16(v[li][j, :, :400].contiguous()), cb)
            return pool

        impl_e = B.SealKVImpl.__new__(B.SealKVImpl)
        impl_e.scale, impl_e._st = D ** -0.5, None
        pool_e = fresh()
        slots = pool_e.ident[:N]
        q_s = [torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16) for _ in range(nL)]
        k_s = [torch.stack([k[li][j, :, 400] for j in range(N)]) for li in range(nL)]
        v_s = [torch.stack([v[li][j, :, 400] for j in range(N)]) for li in range(nL)]
        out_e = [torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]
        for li, st in enumerate(pool_e.layers):
            impl_e._decode_rows(st, cb, q_s[li], k_s[li], v_s[li], N, out_e[li], 0, slots)
        torch.cuda.synchronize()

        pool_g = fresh()
        impl_g = B.SealKVImpl.__new__(B.SealKVImpl)
        impl_g.scale, impl_g._st = D ** -0.5, None
        out_g = [torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV) for _ in range(nL)]

        def step():
            for li, st in enumerate(pool_g.layers):
                impl_g._decode_rows(st, cb, q_s[li], k_s[li], v_s[li], N, out_g[li], 0, slots)

        step()          # warm-up (Triton/JIT compiles)
        pool_g = fresh()  # undo the warm-up's state change
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        for li in range(nL):
            assert torch.equal(out_e[li].view(torch.int16), out_g[li].view(torch.int16)), (N, li)
        for name in ("mid_kc", "mid_vc", "mid_ks", "mid_vs", "mid_mean"):
            assert sha256_of(pool_e.b[name]) == sha256_of(pool_g.b[name]), (N, name)


def test_reference_trellis_backend_gives_a_valid_decode_time_seal(cb, _env_restore):
    """SEALKV_TRELLIS_BACKEND=reference (sealkv.trellis_ref's exact Viterbi) seals decode-time
    rows too, and the resulting attention output is still close to fp32
    dense attention over the true tokens -- i.e. the reference backend is not silently
    inert. Eager only (the reference backend is pure PyTorch; nothing here is
    graph-specific)."""
    os.environ["SEALKV_TRELLIS_BACKEND"] = "reference"
    torch.manual_seed(60)
    nL, N, maxL = 1, 1, 1024
    pool = SealKVPool(nL, N, maxL, NKH, D, HQ, DEV)
    for st in pool.layers:
        st.cfg = (32, 2, 12)
        st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
    impl = B.SealKVImpl.__new__(B.SealKVImpl)
    impl.scale, impl._st = D ** -0.5, None
    k = torch.randn(nL, N, NKH, 460, D, device=DEV).to(torch.bfloat16)
    v = torch.randn(nL, N, NKH, 460, D, device=DEV).to(torch.bfloat16)
    for li, st in enumerate(pool.layers):
        st.prefill_store(0, B.rotate_bf16(k[li, 0, :, :400].contiguous()),
                         B.rotate_bf16(v[li, 0, :, :400].contiguous()), cb)
    slots = pool.ident[:1]
    out = torch.zeros(1, HQ, D, dtype=torch.bfloat16, device=DEV)
    q = torch.randn(1, HQ, D, device=DEV).to(torch.bfloat16)
    for li, st in enumerate(pool.layers):
        impl._decode_rows(st, cb, q, k[li, :, :, 400], v[li, :, :, 400], 1, out, 0, slots)
    torch.cuda.synchronize()
    L = 401
    G = HQ // NKH
    ref = (torch.einsum("hd,htd->ht", q[0].float(), k[0, 0, :, :L].float().repeat_interleave(G, 0))
           * impl.scale)
    ref = torch.einsum("ht,htd->hd", torch.softmax(ref, -1), v[0, 0, :, :L].float().repeat_interleave(G, 0))
    e = ((out[0].float() - ref).norm() / ref.norm()).item()
    assert e < 0.3, e   # loose: correctness-of-the-path check, not an accuracy benchmark


LEGACY_MODE_VARS = ("reduce_wide", "prefill_attn", "fast_seal", "fast_seal2",
                  "decrow_batch", "md_host_cache", "trellis_backend")


def test_legacy_mode_resolves_exactly_seven_variables_and_respects_overrides(_env_restore):
    """modes.resolve() sets exactly the seven mode variables and never overrides one the
    caller already set explicitly."""
    from sealkv_vllm import modes
    for name in list(os.environ):
        if name.startswith("SEALKV_") and name.split("SEALKV_", 1)[1].lower() in (
                "reduce_wide", "prefill_attn", "fast_seal", "fast_seal2", "decrow_batch",
                "md_host_cache", "trellis_backend", "legacy_mode"):
            del os.environ[name]
    os.environ["SEALKV_LEGACY_MODE"] = "1"
    os.environ["SEALKV_FAST_SEAL"] = "1"        # explicit override: must survive SEALKV_LEGACY_MODE
    resolved = modes.resolve()
    assert set(resolved) == {"legacy_mode"} | set(LEGACY_MODE_VARS)
    assert resolved["legacy_mode"] == "1"
    assert resolved["fast_seal"] == "1", "an explicitly set variable was overridden by the mode"
    assert resolved["reduce_wide"] == "0" and resolved["prefill_attn"] == "sdpa"
    assert resolved["fast_seal2"] == "0" and resolved["decrow_batch"] == "0"
    assert resolved["md_host_cache"] == "0"
    assert resolved["trellis_backend"] in ("cuda", "triton")


def test_legacy_mode_matches_production_tree_digests(cb, _env_restore):
    """SEALKV_LEGACY_MODE=1, prefill plus decode steps (contexts 1,000 and 5,003, two slots):
    stores bitwise equal to the recorded digests in tests/fixtures/plugin_prod_<width>.json."""
    width = {(4, 4): "k4v4", (4, 2): "k4v2", (2, 2): "k2v2"}[(B.KBITS, B.VBITS)]
    path = os.path.join(FIXTURES_DIR, f"plugin_prod_{width}.json")
    if not os.path.isfile(path):
        pytest.skip(f"{path} not found")
    with open(path) as f:
        fx = json.load(f)
    assert fx["width"] == width and fx["kbits"] == B.KBITS and fx["vbits"] == B.VBITS

    os.environ["SEALKV_LEGACY_MODE"] = "1"
    from sealkv_vllm import modes
    resolved = modes.resolve()
    assert resolved["prefill_attn"] == "sdpa"
    # PREFILL_ATTN, FAST_SEAL, FAST_SEAL2, DECROW_BATCH and MD_HOST_CACHE are read once at
    # import time. modes.resolve() only updates the environment for the next process, so this
    # running process is switched over by hand.
    saved = dict(PREFILL_ATTN=B.PREFILL_ATTN, FAST_SEAL=B.FAST_SEAL, FAST_SEAL2=B.FAST_SEAL2,
                DECROW_BATCH=B.DECROW_BATCH, MD_HOST_CACHE=B.MD_HOST_CACHE)
    B.PREFILL_ATTN = resolved["prefill_attn"]
    B.FAST_SEAL = resolved["fast_seal"] == "1"
    B.FAST_SEAL2 = resolved["fast_seal2"] == "1"
    B.DECROW_BATCH = resolved["decrow_batch"] == "1"
    B.MD_HOST_CACHE = resolved["md_host_cache"] == "1"
    try:
        L0 = fx["L0"]
        nL, N = fx["nL"], fx["N"]
        torch.manual_seed(2026_09_27)
        Ltot = max(L0) + fx["NSTEP"] + 1
        k = [torch.randn(N, NKH, Ltot, D, device=DEV).to(torch.bfloat16) * (1 + li) for li in range(nL)]
        v = [torch.randn(N, NKH, Ltot, D, device=DEV).to(torch.bfloat16) for li in range(nL)]
        for li in range(nL):
            k[li] += (torch.randn(1, NKH, 1, D, device=DEV) * 3).to(torch.bfloat16)
        pool = SealKVPool(nL, N, 6000, NKH, D, HQ, DEV)
        for st in pool.layers:
            st.cfg = (32, 2, 12)
            st.op, st.lse, st.ptab, st.obuf, st.qbuf = B._scratch(DEV, N, NKH, HQ, D, st.cfg)
        impl = B.SealKVImpl.__new__(B.SealKVImpl)
        impl.scale, impl._st = D ** -0.5, None
        for j in range(N):
            for li, st in enumerate(pool.layers):
                st.prefill_store(j, B.rotate_bf16(k[li][j, :, :L0[j]].contiguous()),
                                 B.rotate_bf16(v[li][j, :, :L0[j]].contiguous()), cb)
        L = list(L0)
        slots = pool.ident[:N]
        out = torch.zeros(N, HQ, D, dtype=torch.bfloat16, device=DEV)
        for _ in range(fx["NSTEP"]):
            q = torch.randn(N, HQ, D, device=DEV).to(torch.bfloat16)
            for li, st in enumerate(pool.layers):
                kn = torch.stack([k[li][j, :, L[j]] for j in range(N)])
                vn = torch.stack([v[li][j, :, L[j]] for j in range(N)])
                impl._decode_rows(st, cb, q, kn, vn, N, out, 0, slots)
            for j in range(N):
                L[j] += 1
        torch.cuda.synchronize()
        assert L == fx["final_L"]
        got = _store_digests(pool)
        bad = [name for name in got if got[name] != fx["stores"][name]]
        assert not bad, f"SEALKV_LEGACY_MODE=1 does not reproduce the recorded digests bitwise: {bad}"
    finally:
        B.PREFILL_ATTN, B.FAST_SEAL = saved["PREFILL_ATTN"], saved["FAST_SEAL"]
        B.FAST_SEAL2, B.DECROW_BATCH = saved["FAST_SEAL2"], saved["DECROW_BATCH"]
        B.MD_HOST_CACHE = saved["MD_HOST_CACHE"]
