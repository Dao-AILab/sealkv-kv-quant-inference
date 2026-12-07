"""Quantizers for the simulated (fake-quant) block codec.

The trellis codes come from ``sealkv.trellis.quantize``, which returns raw symbols.
``dequantize`` rebuilds values from those symbols with the state rule used by
``sealkv.codec.dequant_tokens``, generalized to any (K, T).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional

import torch

from sealkv import rotation as _rotation_mod
from sealkv.codebook import load_codebook


class _Rotation:
    """One shared Hadamard rotation for a given ``(head_dim, seed)``."""

    def __init__(self, head_dim: int, seed: int):
        self.head_dim = head_dim
        self.seed = seed

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return _rotation_mod.rotate(x, seed=self.seed)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return _rotation_mod.unrotate(x, seed=self.seed)


class _IdentityRotation:
    """The ``rot=none`` ablation: ``apply``/``inverse`` are no-ops."""

    head_dim = None
    seed = None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x


def get_rotation(head_dim: int, seed: int = 0, identity: bool = False):
    """Return the shared rotation for ``(head_dim, seed, identity)``. The K and V quantizers
    built from one spec get the same object."""
    return _get_rotation_cached(head_dim, seed, identity)


@functools.lru_cache(maxsize=None)
def _get_rotation_cached(head_dim: int, seed: int, identity: bool):
    return _IdentityRotation() if identity else _Rotation(head_dim, seed)


class KVQuantizer:
    """Base class: a stateless ``encode_decode(x) -> x_hat`` round trip."""

    name = "base"

    def encode_decode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class FP16Identity(KVQuantizer):
    """No quantization: ``encode_decode`` returns its input unchanged."""

    name = "fp16"

    def __init__(self):
        self.rotation = None

    def encode_decode(self, x: torch.Tensor) -> torch.Tensor:
        return x


@dataclass
class SimConfig:
    """Parameters for :class:`TrellisQuantizer`.

    L, K, T: the trellis parameters for ``sealkv.trellis.quantize``. Only the L=10 codebook
      (``sealkv.codebook``) ships. ``K`` is the payload bit width. ``T`` is the row length
      quantized at once (128, or 64 for GPT-OSS's head_dim).
    seed: the Hadamard rotation's sign-vector seed.
    block_mean_size: > 0 selects the block-mean path of ``encode_decode``. The streaming
      codec does its own block-mean subtraction and does not use this path.
    """

    L: int = 10
    K: int = 4
    T: int = 128
    seed: int = 0
    block_mean_size: int = 0


def dequantize(sym: torch.Tensor, codebook: torch.Tensor, K: int, L: int = 10) -> torch.Tensor:
    """Reconstruct trellis values from ``sym [..., T]`` uint8 symbols in ``[0, 2**K)``.

    ``state[d] = sym[d] | sym[d+1] << K | sym[d+2] << 2K | ...`` (indices mod T, masked to
    L bits) -- the tail-biting state rule ``sealkv.trellis_ref`` documents and
    ``sealkv.codec.dequant_tokens`` hard-codes for the served K=4, T=128 case; this is the
    same rule, generalised to any ``(K, T)`` with ``K * T >= L``.
    """
    T = sym.shape[-1]
    W = -(-L // K)  # ceil(L / K): symbols needed to cover L bits
    dev = sym.device
    d_idx = torch.arange(T, device=dev)
    off = torch.arange(W, device=dev)
    idx = (d_idx[:, None] + off[None, :]) % T                     # [T, W]
    syms = sym.to(torch.int64)[..., idx]                          # [..., T, W]
    shifts = off * K
    state = (syms << shifts).sum(dim=-1) & ((1 << L) - 1)         # [..., T]
    cb = codebook.to(torch.float32).to(dev)
    return cb[state]


class TrellisQuantizer(KVQuantizer):
    """Quantizer for K or V that keeps its output in the rotated basis, with a per-(token,
    head) std rescale.

    Pipeline::

        K_h     = K @ H                        (rotation.apply)
        std     = std_d(K_h)                   (per (batch, head, token))
        K_n     = K_h * (2 / std)              (std(K_n) ~= 2, the codebook's N(0, 4) target)
        sym     = sealkv.trellis.quantize(K_n, codebook, K, T)
        K_n_hat = dequantize(sym, codebook, K, L)
        K_h_hat = K_n_hat / (2 / std)
        return  K_h_hat                        (still rotated)

    There is no inverse rotation. The caller rotates Q to match, so ``(QH)(K_hat H)^T`` equals
    ``Q K_hat^T``.
    """

    name_template = "sealkv_v3_L{L}K{K}T{T}"

    def __init__(self, config: Optional[SimConfig] = None, head_dim: int = 128,
                identity_rotation: bool = False):
        self.config = config or SimConfig()
        self.head_dim = head_dim
        if head_dim % self.config.T != 0:
            raise ValueError(f"head_dim={head_dim} not divisible by T={self.config.T}")
        if self.config.K * self.config.T < self.config.L:
            raise ValueError(f"K*T={self.config.K * self.config.T} < L={self.config.L}")
        self.rotation = get_rotation(head_dim=head_dim, seed=self.config.seed, identity=identity_rotation)
        self.codebook = load_codebook()
        self.name = self.name_template.format(L=self.config.L, K=self.config.K, T=self.config.T)
        if self.config.block_mean_size > 0:
            self.name += f"_v4B{self.config.block_mean_size}"

    def _round_trip(self, K_h: torch.Tensor) -> torch.Tensor:
        """One CPTC round trip on an already-rotated tensor ``K_h [..., head_dim]``."""
        std = K_h.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12)
        scale = 2.0 / std
        T = self.config.T
        K_n = (K_h * scale).reshape(-1, T)
        cb = self.codebook.to(K_n.device)
        sym = _quantize(K_n, cb, self.config.K, T)
        K_n_hat = dequantize(sym, cb, self.config.K, self.config.L).reshape_as(K_h)
        return K_n_hat.to(torch.float32) / scale

    def encode_decode(self, K: torch.Tensor) -> torch.Tensor:
        """Round-trip ``K [B, H, S, head_dim]`` (any S). Returns the same shape, still
        rotated, in ``K``'s dtype."""
        if K.shape[-1] != self.head_dim:
            raise ValueError(f"input head_dim={K.shape[-1]} != configured {self.head_dim}")
        orig_dtype = K.dtype
        if self.config.block_mean_size > 0:
            return self._encode_decode_v4(K).to(orig_dtype)
        K_h = self.rotation.apply(K.to(torch.float32))
        return self._round_trip(K_h).to(orig_dtype)

    def _encode_decode_v4(self, K: torch.Tensor) -> torch.Tensor:
        """Block-mean ("v4") round trip: partition the seq axis into full blocks of
        ``block_mean_size`` plus a trailing partial block; each full block is
        block-mean-centered (original basis), rotated, CPTC round-tripped, and has its
        (rotated) mean added back; the trailing partial block is returned raw-rotated
        (bf16-exact), playing the role of the streaming codec's dense tail."""
        B_batch, H, S, d = K.shape
        Bb = self.config.block_mean_size
        x = K.to(torch.float32)
        n_full = S // Bb
        r = S - n_full * Bb
        out = torch.empty_like(x)
        if n_full > 0:
            full = x[:, :, : n_full * Bb, :]
            blocks = full.reshape(B_batch, H, n_full, Bb, d)
            mu = blocks.mean(dim=3, keepdim=True)
            centered = (blocks - mu).reshape(B_batch, H, n_full * Bb, d)
            centered_rot = self.rotation.apply(centered)
            stored_full = self._round_trip(centered_rot)
            mu_rot = self.rotation.apply(mu.reshape(B_batch, H, n_full, d))
            mu_rot_full = mu_rot.unsqueeze(3).expand(B_batch, H, n_full, Bb, d) \
                .reshape(B_batch, H, n_full * Bb, d)
            out[:, :, : n_full * Bb, :] = stored_full + mu_rot_full
        if r > 0:
            tail = x[:, :, n_full * Bb:, :]
            out[:, :, n_full * Bb:, :] = self.rotation.apply(tail)
        return out


def _quantize(K_n: torch.Tensor, codebook: torch.Tensor, K: int, T: int) -> torch.Tensor:
    from sealkv import trellis
    return trellis.quantize(K_n.to(torch.float16).contiguous(), codebook.to(torch.float16), K, T)
