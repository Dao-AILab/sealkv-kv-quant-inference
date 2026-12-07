"""Shared test-data builders for the K4V4 fused decode kernel, used by
``tests/test_kernel_k4v4.py`` and ``tests/test_plugin_release.py``.

Importing this module does not touch a GPU; a GPU is only used inside function bodies.
The K4V2 and K2V2 kernel tests keep their own copies of the analogous helpers, because
their dequantization step differs.
"""
from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional

import torch

from sealkv import codec, pack
from sealkv.kernels.k4v4 import HEAD_TOK as HEAD, TAIL_TOK as TAIL, pack_sealkv_middle
from tests.reference.dense_attention import fp32_attn, relerr  # noqa: F401  (re-exported)

D = 128
DEV = "cuda"

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def sha256_of(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's raw contiguous bytes, used by the golden-fixture tests that
    compare against ``tests/fixtures/decode_{k4v4,k4v2,k2v2}.json``."""
    # bf16 has no NumPy dtype, so hash its raw bit pattern via an int16 reinterpret view.
    return hashlib.sha256(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


def ring_roll_batch(x_nat: torch.Tensor, S: int) -> torch.Tensor:
    """Same shift as ``ring_layout``, applied to a whole batch at once (every row shares the
    same frame length ``S``); used by the golden-fixture tests, which do not have a per-row
    ``seq_lens``."""
    return torch.roll(x_nat, shifts=int((S - HEAD - TAIL) % TAIL), dims=-2)


def fast_seal_role(x_mid: torch.Tensor, K: int, pack_fn, seed: int) -> Dict[str, torch.Tensor]:
    """A cheap stand-in for ``codec.seal_blocks`` (and its 2-bit siblings) used to build the
    middle in the kernel tests, in place of the trellis encoder.

    The trellis search is ``O(rows * 2**(2*(L-K)))`` and runs out of memory at kernel-test
    shapes (B=4, SM=2048 alone asks for 256 GiB), so this keeps the cheap INT4 block-mean step
    and replaces the residual search with random valid symbols and a positive per-token scale.
    The output has the same shapes and dtypes as the real encoder, and the kernel and its
    dequantization reference only need self-consistent codes.
    Returns ``dict(codes, scale, u, mus)``.
    """
    B, Hkv, SM, D = x_mid.shape
    assert SM % 16 == 0 and D == 128
    nb = SM // 16
    xblk = x_mid.reshape(B, Hkv, nb, 16, D)
    u, mus, _mu_hat = codec.int4_block_mean(xblk)                    # real, O(rows), no search
    dev = x_mid.device
    g = torch.Generator(device=dev).manual_seed(seed)
    sym = torch.randint(0, 1 << K, (B, Hkv, nb, 16, D), generator=g, device=dev, dtype=torch.uint8)
    codes = pack_fn(sym).reshape(B, Hkv, SM, -1).contiguous()
    scale = (torch.rand(B, Hkv, SM, generator=g, device=dev) * 0.1 + 0.05).to(torch.bfloat16)
    return dict(codes=codes, scale=scale, u=u, mus=mus)

# bf16 P weights and a bf16 output floor limit agreement to about 1e-3, so the tolerance
# against the fp32 dequantized reference is set a little above that floor.
TOL = 5e-3

CFGS = [(32, 2, 12), (32, 3, 8), (32, 2, 11), (32, 3, 7), (32, 2, 8), (32, 3, 6), (32, 2, 6),
        (32, 2, 4), (32, 4, 4), (16, 2, 12), (16, 3, 12), (16, 4, 10),
        (16, 2, 8), (16, 3, 8), (16, 4, 8)]


def build(cb: torch.Tensor, B: int, SM: int, Hkv: int = 8, Hq: int = 32, seed: int = 0,
         bias: float = 2.0, qscale: float = 0.3, kscale: float = 0.4) -> Dict[str, torch.Tensor]:
    """Random rotated-basis cache with a per-``(b, h, channel)`` bias on the middle, so block
    means matter. Returns the kernel arguments ``kc``, ``ks``, ``vc``, ``vs``, ``mean``, plus
    ``q``, ``kh``, ``vh``, ``kt``, ``vt``."""
    g = torch.Generator("cpu").manual_seed(seed)
    rn = lambda *sh, sc=1.0: torch.randn(*sh, generator=g) * sc
    q = rn(B, Hq, D, sc=qscale).to(torch.bfloat16).to(DEV)
    kh, vh = [rn(B, Hkv, HEAD, D, sc=kscale).to(torch.bfloat16).to(DEV) for _ in range(2)]
    kt, vt = [rn(B, Hkv, TAIL, D, sc=kscale).to(torch.bfloat16).to(DEV) for _ in range(2)]
    kb = rn(B, Hkv, 1, D, sc=bias)
    vb = rn(B, Hkv, 1, D, sc=bias)
    # A slow per-block drift on top of the bias so consecutive blocks differ.
    drift_k = rn(B, Hkv, SM // 16, 1, D, sc=bias / 4).repeat_interleave(16, dim=2).reshape(B, Hkv, SM, D)
    drift_v = rn(B, Hkv, SM // 16, 1, D, sc=bias / 4).repeat_interleave(16, dim=2).reshape(B, Hkv, SM, D)
    kmid = (rn(B, Hkv, SM, D, sc=kscale) + kb + drift_k).to(torch.bfloat16).to(DEV)
    vmid = (rn(B, Hkv, SM, D, sc=kscale) + vb + drift_v).to(torch.bfloat16).to(DEV)
    # Real INT4 block means, random residual codes (see fast_seal_role).
    sk = fast_seal_role(kmid, K=4, pack_fn=pack.pack_nibbles_to_int32, seed=2 * seed + 1)
    sv = fast_seal_role(vmid, K=4, pack_fn=pack.pack_nibbles_to_int32, seed=2 * seed + 2)
    a = dict(kc=sk["codes"], ks=sk["scale"], vc=sv["codes"], vs=sv["scale"],
            mean=codec.pack_mean_records(sk["u"], sv["u"], sk["mus"], sv["mus"]))
    # kt/vt are in natural order (token S-256+i at index i); run() converts them to ring order.
    a.update(q=q, kh=kh, vh=vh, kt=kt, vt=vt)
    return a


def ring_layout(x_nat: torch.Tensor, S: int) -> torch.Tensor:
    """Natural tail ``[.., 256, D]`` (index i = frame token ``S-256+i``) -> kernel ring rows
    (token ``n`` at row ``(n-128) & 255``), for one sequence with frame length ``S >= 384``."""
    return torch.roll(x_nat, shifts=int((S - HEAD - TAIL) % TAIL), dims=-2)


def deq_middle(a: Dict[str, torch.Tensor], cb: torch.Tensor):
    B, Hkv, SM, _ = a["kc"].shape
    u_k, u_v, kmus, vmus = codec.unpack_mean_records(a["mean"])
    out = []
    for c, s, u, m in ((a["kc"], a["ks"], u_k, kmus), (a["vc"], a["vs"], u_v, vmus)):
        x = codec.dequant_blocks(c.reshape(B, Hkv, SM // 16, 16, 16),
                                 s.reshape(B, Hkv, SM // 16, 16), u, m, cb)
        out.append(x.reshape(B, Hkv, SM, D).float())
    return out


def reference(a: Dict[str, torch.Tensor], cb: torch.Tensor, sm: float = D ** -0.5,
             SMv: Optional[int] = None) -> torch.Tensor:
    kmid, vmid = deq_middle(a, cb)
    if SMv is not None:
        kmid, vmid = kmid[:, :, :SMv], vmid[:, :, :SMv]
    K = torch.cat([a["kh"].float(), kmid, a["kt"].float()], 2)
    V = torch.cat([a["vh"].float(), vmid, a["vt"].float()], 2)
    return fp32_attn(a["q"], K, V, sm)


def run(a: Dict[str, torch.Tensor], cb: torch.Tensor, **kw) -> torch.Tensor:
    """Launches the kernel on the test tensors; the natural-order tail is re-laid out per row
    for the frame length each row runs with (``seq_lens[i]``, else ``seqlen``, else the
    buffer's own allocated length)."""
    from sealkv.kernels.k4v4 import sealkv_decode
    B = a["q"].shape[0]
    if kw.get("seq_lens") is not None:
        lens = kw["seq_lens"].tolist()
    else:
        lens = [kw.get("seqlen") or (a["kc"].shape[2] + HEAD + TAIL)] * B
    kt = torch.stack([ring_layout(a["kt"][i], lens[i]) for i in range(B)])
    vt = torch.stack([ring_layout(a["vt"][i], lens[i]) for i in range(B)])
    return sealkv_decode(a["q"], a["kh"], a["vh"], a["kc"], a["ks"], a["vc"], a["vs"],
                         kt, vt, a["mean"], cb, **kw)


# ------------------------------------------------------------------------- exact-frame tests
def true_seq(B: int, L: int, Hkv: int = 8, Hq: int = 32, seed: int = 0):
    """A true ``L``-token rotated-basis sequence with a strong per-channel bias on the middle
    (so block means matter) -> ``(q, K, V)`` natural ``[B, Hkv, L, D]``."""
    g = torch.Generator("cpu").manual_seed(seed)
    rn = lambda *sh, sc=1.0: torch.randn(*sh, generator=g) * sc
    q = rn(B, Hq, D, sc=0.3).to(torch.bfloat16).to(DEV)
    bias_k = rn(B, Hkv, 1, D, sc=2.0)
    bias_v = rn(B, Hkv, 1, D, sc=2.0)
    K = (rn(B, Hkv, L, D, sc=0.4) + bias_k).to(torch.bfloat16).to(DEV)
    V = (rn(B, Hkv, L, D, sc=0.4) + bias_v).to(torch.bfloat16).to(DEV)
    return q, K, V


def stores_from_true(K: torch.Tensor, V: torch.Tensor, L: int, SM_alloc: int, cb: torch.Tensor,
                     garbage: bool = True, seed: int = 1) -> Dict[str, torch.Tensor]:
    """Lays a true sequence out as the plugin does: sink = tokens ``[0, min(L, 128))``, ring
    rows ``(pos-128) % 256``, and sealed middle rows for tokens ``[128, 128 + ceil16(L-128))``
    (zero-padded past ``L``). Rows the kernel must not read are filled with garbage unless
    ``garbage=False``."""
    B, Hkv, _, _ = K.shape
    g = torch.Generator("cpu").manual_seed(seed)

    def junk(*sh):
        return (torch.randn(*sh, generator=g) * 50).to(torch.bfloat16).to(DEV) if garbage \
            else torch.zeros(*sh, dtype=torch.bfloat16, device=DEV)

    kh, vh = junk(B, Hkv, HEAD, D), junk(B, Hkv, HEAD, D)
    kt, vt = junk(B, Hkv, TAIL, D), junk(B, Hkv, TAIL, D)
    ns = min(L, HEAD)
    kh[:, :, :ns] = K[:, :, :ns]
    vh[:, :, :ns] = V[:, :, :ns]
    lo_ = max(HEAD, L - TAIL)
    pos = torch.arange(lo_, max(lo_, L), device=DEV)
    if pos.numel():
        rows = (pos - HEAD) % TAIL
        kt[:, :, rows] = K[:, :, pos]
        vt[:, :, rows] = V[:, :, pos]
    nmid = max(0, L - HEAD)
    nmid16 = (nmid + 15) // 16 * 16
    assert nmid16 <= SM_alloc
    kmid = torch.zeros(B, Hkv, max(nmid16, 16), D, dtype=torch.bfloat16, device=DEV)
    vmid = torch.zeros_like(kmid)
    kmid[:, :, :nmid] = K[:, :, HEAD:HEAD + nmid]
    vmid[:, :, :nmid] = V[:, :, HEAD:HEAD + nmid]
    sk = fast_seal_role(kmid, K=4, pack_fn=pack.pack_nibbles_to_int32, seed=2 * seed + 1)
    sv = fast_seal_role(vmid, K=4, pack_fn=pack.pack_nibbles_to_int32, seed=2 * seed + 2)
    m = dict(kc=sk["codes"], ks=sk["scale"], vc=sv["codes"], vs=sv["scale"],
            mean=codec.pack_mean_records(sk["u"], sv["u"], sk["mus"], sv["mus"]))
    a: Dict[str, torch.Tensor] = {}
    for k_ in ("kc", "vc"):
        t = torch.randint(-2**31, 2**31 - 1, (B, Hkv, SM_alloc, 16), dtype=torch.int32, device=DEV) \
            if garbage else torch.zeros(B, Hkv, SM_alloc, 16, dtype=torch.int32, device=DEV)
        t[:, :, :m[k_].shape[2]] = m[k_]
        a[k_] = t
    for k_ in ("ks", "vs"):
        t = junk(B, Hkv, SM_alloc)
        t[:, :, :m[k_].shape[2]] = m[k_]
        a[k_] = t
    mean = torch.randint(-2**31, 2**31 - 1, (B, Hkv, SM_alloc // 16, 36), dtype=torch.int32, device=DEV) \
        if garbage else torch.zeros(B, Hkv, SM_alloc // 16, 36, dtype=torch.int32, device=DEV)
    mean[:, :, :m["mean"].shape[2]] = m["mean"]
    a["mean"] = mean
    a.update(kh=kh, vh=vh, kt=kt, vt=vt, mid_deq=deq_middle(m, cb))
    return a


def frame_reference(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, a: Dict[str, torch.Tensor],
                    L: int, sm: float = D ** -0.5) -> torch.Tensor:
    """fp32 attention over exactly the tokens ``[0, L)``, each once: the true sink, the
    dequantized middle, and the true ring."""
    S = (L + 31) & ~31
    nmid = max(0, S - HEAD - TAIL)
    kd, vd = a["mid_deq"]
    Kf = torch.cat([K[:, :, :min(L, HEAD)].float(), kd[:, :, :nmid], K[:, :, HEAD + nmid:L].float()], 2)
    Vf = torch.cat([V[:, :, :min(L, HEAD)].float(), vd[:, :, :nmid], V[:, :, HEAD + nmid:L].float()], 2)
    assert Kf.shape[2] == L
    return fp32_attn(q, Kf, Vf, sm)
