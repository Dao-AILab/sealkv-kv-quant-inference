"""Correctness gate for the K4V2 fused decode kernel (``sealkv/csrc/k4v2_decode.cu``).

Reference = fp32 softmax attention over ``[dense sink | dequantized middle | dense ring]``.
The middle is dequantized by ``sealkv.codec.dequant_blocks`` (K, 4-bit) and
``sealkv.codec2.dequant_blocks_v2`` (V, 2-bit). The codecs are checked in ``test_codec_v2.py``,
so a mismatch here is a kernel bug.

Also covers ragged frame lengths, slot-map indirection, direct-vs-balanced parity, every
launcher config, and ablations showing that the 2-bit V codes and the V block means are read
by the kernel.

The middle is sealed with ``tests._builders.fast_seal_role`` rather than the real trellis
encoder, which is too slow at these shapes.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

from sealkv import codebook as cb_mod
from sealkv import codec, codec2, pack
from sealkv.kernels.k4v2 import pack_sealkv_middle_v2, sealkv_k4v2_decode
from tests._builders import fast_seal_role
from tests.reference.dense_attention import fp32_attn, relerr

pytestmark = [pytest.mark.gpu, pytest.mark.radeon]

DEV = "cuda"
HEAD, TAIL, D = 128, 256, 128
CFGS = [(32, 2, 12), (32, 3, 8), (32, 2, 11), (32, 3, 7), (32, 2, 8), (32, 3, 6), (32, 2, 6),
        (32, 2, 4), (32, 4, 4), (16, 2, 12), (16, 3, 12), (16, 4, 10),
        (16, 2, 8), (16, 3, 8), (16, 4, 8)]
TOL = 5e-3


@pytest.fixture
def CB():
    return cb_mod.load_codebook().to(DEV).contiguous()


@pytest.fixture(autouse=True)
def _cuda_empty_cache_between_tests():
    """Frees PyTorch's CUDA caching-allocator pool after every test in this file: many
    parametrized cases here allocate several-GB tensors, and letting freed blocks pile up
    across dozens of cases in one process can raise a spurious torch.OutOfMemoryError well
    before any single case's own live tensors would exceed the GPU's memory."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build(cb, B, SM, Hkv=8, Hq=32, seed=0, bias=2.0, qscale=0.3, kscale=0.4):
    g = torch.Generator("cpu").manual_seed(seed)
    rn = lambda *sh, sc=1.0: torch.randn(*sh, generator=g) * sc
    q = rn(B, Hq, D, sc=qscale).to(torch.bfloat16).to(DEV)
    kh, vh = [rn(B, Hkv, HEAD, D, sc=kscale).to(torch.bfloat16).to(DEV) for _ in range(2)]
    kt, vt = [rn(B, Hkv, TAIL, D, sc=kscale).to(torch.bfloat16).to(DEV) for _ in range(2)]
    kb, vb = rn(B, Hkv, 1, D, sc=bias), rn(B, Hkv, 1, D, sc=bias)
    dk = rn(B, Hkv, SM // 16, 1, D, sc=bias / 4).repeat_interleave(16, 2).reshape(B, Hkv, SM, D)
    dv = rn(B, Hkv, SM // 16, 1, D, sc=bias / 4).repeat_interleave(16, 2).reshape(B, Hkv, SM, D)
    kmid = (rn(B, Hkv, SM, D, sc=kscale) + kb + dk).to(torch.bfloat16).to(DEV)
    vmid = (rn(B, Hkv, SM, D, sc=kscale) + vb + dv).to(torch.bfloat16).to(DEV)
    sk = fast_seal_role(kmid, K=4, pack_fn=pack.pack_nibbles_to_int32, seed=2 * seed + 1)
    sv = fast_seal_role(vmid, K=2, pack_fn=codec2.pack_v2, seed=2 * seed + 2)
    a = dict(kc=sk["codes"], ks=sk["scale"], vc=sv["codes"], vs=sv["scale"],
            mean=codec.pack_mean_records(sk["u"], sv["u"], sk["mus"], sv["mus"]))
    a.update(q=q, kh=kh, vh=vh, kt=kt, vt=vt)
    return a


def ring_layout(x_nat, S):
    return torch.roll(x_nat, shifts=int((S - HEAD - TAIL) % TAIL), dims=-2)


def deq_middle(a, cb):
    B, Hkv, SM, _ = a["kc"].shape
    nb = SM // 16
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(a["mean"])
    km = codec.dequant_blocks(a["kc"].reshape(B, Hkv, nb, 16, 16),
                              a["ks"].reshape(B, Hkv, nb, 16), u_k, kmus, cb)
    vm = codec2.dequant_blocks_v2(a["vc"].reshape(B, Hkv, nb, 16, 8),
                                  a["vs"].reshape(B, Hkv, nb, 16), u_v, vmus, cb)
    return km.reshape(B, Hkv, SM, D).float(), vm.reshape(B, Hkv, SM, D).float()


def reference(a, cb, sm=D ** -0.5, SMv=None):
    kmid, vmid = deq_middle(a, cb)
    if SMv is not None:
        kmid, vmid = kmid[:, :, :SMv], vmid[:, :, :SMv]
    K = torch.cat([a["kh"].float(), kmid, a["kt"].float()], 2)
    V = torch.cat([a["vh"].float(), vmid, a["vt"].float()], 2)
    return fp32_attn(a["q"], K, V, sm)


def run(a, cb, **kw):
    B = a["q"].shape[0]
    if kw.get("seq_lens") is not None:
        lens = kw["seq_lens"].tolist()
    else:
        lens = [kw.get("seqlen") or (a["kc"].shape[2] + HEAD + TAIL)] * B
    kt = torch.stack([ring_layout(a["kt"][i], lens[i]) for i in range(B)])
    vt = torch.stack([ring_layout(a["vt"][i], lens[i]) for i in range(B)])
    return sealkv_k4v2_decode(a["q"], a["kh"], a["vh"], a["kc"], a["ks"], a["vc"], a["vs"],
                              kt, vt, a["mean"], cb, **kw)


@pytest.mark.parametrize("SM,B,Hq", [(32, 4, 32), (64, 2, 32), (128, 3, 32), (640, 2, 32),
                                     (2048, 2, 32), (2048, 1, 64), (16000, 1, 32)])
def test_matches_fp32_dequant(CB, SM, B, Hq):
    a = build(CB, B, SM, Hq=Hq, seed=SM * 7 + B)
    e = relerr(run(a, CB), reference(a, CB))
    assert e < TOL, e


@pytest.mark.parametrize("cfg", CFGS)
@pytest.mark.hopper
def test_all_configs(CB, cfg):
    a = build(CB, 2, 512, seed=int(sum(cfg)))
    assert relerr(run(a, CB, cfg=cfg), reference(a, CB)) < TOL


def test_direct_matches_balanced(CB):
    a = build(CB, 3, 512, seed=5)
    assert relerr(run(a, CB, balanced=False), reference(a, CB)) < TOL


@pytest.mark.parametrize("L", [384, 385, 415, 416, 512, 700, 1023, 1024])
def test_exact_frame_ragged(CB, L):
    """Per-slot device lengths: the frame must cover ``[0, L)`` exactly once."""
    SM = 1024
    a = build(CB, 2, SM, seed=L)
    lens = torch.tensor([L, L - 32], dtype=torch.int32, device=DEV)
    out = run(a, CB, seqlen=SM + HEAD + TAIL, seq_lens=lens)
    for i in range(2):
        Li = int(lens[i])
        S = (Li + 31) & ~31
        smx = max(0, S - HEAD - TAIL)
        kmid, vmid = deq_middle(a, CB)
        rlo = max(HEAD + smx, min(Li, HEAD))
        idx = list(range(0, min(Li, HEAD))) + list(range(HEAD, HEAD + smx)) + list(range(rlo, Li))
        kt = ring_layout(a["kt"][i], Li)
        vt = ring_layout(a["vt"][i], Li)
        K = torch.stack([torch.cat([a["kh"][i, h].float(), kmid[i, h], kt[h].float()], 0)
                         for h in range(8)])
        V = torch.stack([torch.cat([a["vh"][i, h].float(), vmid[i, h], vt[h].float()], 0)
                         for h in range(8)])
        # frame token n -> row: sink n, middle HEAD+(n-HEAD), ring HEAD+SM+((n-HEAD)%TAIL)
        sel = [n if n < HEAD else (HEAD + (n - HEAD) if n < HEAD + smx
                                   else HEAD + SM + ((n - HEAD) % TAIL)) for n in idx]
        sel = torch.tensor(sel, device=DEV)
        ref = fp32_attn(a["q"][i:i + 1], K[None][:, :, sel], V[None][:, :, sel], D ** -0.5)
        assert relerr(out[i:i + 1], ref) < TOL, (L, i)


def test_slot_map_permutation(CB):
    """``slot_map`` must permute the STORE rows without touching q/out row order."""
    B, SM = 4, 512
    a = build(CB, B, SM, seed=9)
    perm = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=DEV)
    lens = torch.full((B,), SM + HEAD + TAIL, dtype=torch.int32, device=DEV)
    out = run(a, CB, seqlen=SM + HEAD + TAIL, seq_lens=lens, slot_map=perm)
    for i in range(B):
        b = {k: (v[perm[i].item():perm[i].item() + 1] if torch.is_tensor(v) and v.shape[0] == B
                 else v) for k, v in a.items()}
        b["q"] = a["q"][i:i + 1]
        assert relerr(out[i:i + 1], reference(b, CB)) < TOL, i


def test_v_codes_and_v_mean_are_live(CB):
    """Ablations: zeroing the 2-bit V codes or the V block-mean scales must move the output a
    lot (and by the analytically predicted amount for the mean)."""
    a = build(CB, 2, 512, seed=11)
    base = run(a, CB)
    a2 = dict(a)
    a2["vc"] = torch.zeros_like(a["vc"])
    assert relerr(run(a2, CB), base) > 0.05
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(a["mean"])
    a3 = dict(a)
    a3["mean"] = codec.pack_mean_records(u_k, u_v, kmus, torch.zeros_like(vmus))
    got = run(a3, CB)
    kmid, _ = deq_middle(a, CB)
    vnm = codec2.dequant_tokens_v2(a["vc"].reshape(2, 8, 32, 16, 8),
                                   a["vs"].reshape(2, 8, 32, 16),
                                   torch.zeros(1, device=DEV), CB).reshape(2, 8, 512, D).float()
    K = torch.cat([a["kh"].float(), kmid, a["kt"].float()], 2)
    V = torch.cat([a["vh"].float(), vnm, a["vt"].float()], 2)
    assert relerr(got, fp32_attn(a["q"], K, V, D ** -0.5)) < TOL


def test_pack_sealkv_middle_v2_uses_the_real_encoder(CB):
    """``pack_sealkv_middle_v2`` calls the real trellis encoder. It runs at a tiny shape
    because the encoder is slow."""
    g = torch.Generator("cpu").manual_seed(3)
    kmid = (torch.randn(1, 1, 16, D, generator=g) * 0.4).to(torch.bfloat16).to(DEV)
    vmid = (torch.randn(1, 1, 16, D, generator=g) * 0.4).to(torch.bfloat16).to(DEV)
    out = pack_sealkv_middle_v2(kmid, vmid, CB)
    assert out["kc"].shape == (1, 1, 16, 16) and out["kc"].dtype == torch.int32
    assert out["vc"].shape == (1, 1, 16, 8) and out["vc"].dtype == torch.int32
    assert out["mean"].shape == (1, 1, 1, 36) and out["mean"].dtype == torch.int32
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(out["mean"])
    km = codec.dequant_blocks(out["kc"].reshape(1, 1, 1, 16, 16), out["ks"].reshape(1, 1, 1, 16),
                              u_k, kmus, CB)
    vm = codec2.dequant_blocks_v2(out["vc"].reshape(1, 1, 1, 16, 8), out["vs"].reshape(1, 1, 1, 16),
                                  u_v, vmus, CB)
    assert relerr(km.reshape(1, 1, 16, D), kmid) < 0.5
    assert relerr(vm.reshape(1, 1, 16, D), vmid) < 0.5


# --------------------------------------------------------------------- golden fixture
FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def _sha256(t):
    # bf16 has no NumPy dtype, so hash its raw bit pattern via an int16 reinterpret view.
    return hashlib.sha256(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


def _load_fixture():
    path = os.path.join(FIXTURES_DIR, "decode_k4v2.json")
    if not os.path.exists(path):
        pytest.skip(f"{path} not found")
    with open(path) as f:
        return json.load(f)


@pytest.mark.parametrize("i", range(6))
@pytest.mark.hopper
def test_golden_fixture_matches_production_tree(monkeypatch, CB, i):
    """``SEALKV_REDUCE_WIDE=0`` forces the one-warp merge. Output must match the recorded
    reference digest bitwise."""
    d = _load_fixture()
    shape = d["shapes"][i]
    a = build(CB, shape["B"], shape["SM"], seed=shape["seed"])
    # run() itself rolls a["kt"]/a["vt"] from natural to ring order -- do not roll them again.
    monkeypatch.setenv("SEALKV_REDUCE_WIDE", "0")
    out = run(a, CB, balanced=True)
    assert _sha256(out) == shape["prod_sha256"], (i, shape["B"], shape["SM"])


@pytest.mark.parametrize("i", range(6))
@pytest.mark.hopper
def test_golden_fixture_matches_fast_tree(CB, i):
    """Default settings must match the recorded reference digest bitwise."""
    d = _load_fixture()
    shape = d["shapes"][i]
    a = build(CB, shape["B"], shape["SM"], seed=shape["seed"])
    out = run(a, CB, balanced=True)
    assert _sha256(out) == shape["fast_sha256"], (i, shape["B"], shape["SM"])
