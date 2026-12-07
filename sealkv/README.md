# sealkv: codec and kernels

The SealKV codec and its CUDA kernels. For each attention head, each 16-token block is

1. rotated with a randomized Hadamard transform (RHT), so no single channel dominates the error;
2. centered by its per-channel block mean, stored in INT4 (block-mean subtraction, BMS);
3. scaled per token and coded with a CPTC trellis code (L = 10, 128 values per token): a tail-biting Viterbi search
   picks the bitstream that minimizes squared error, and each value is read from a 10-bit window of it through a
   1,024-entry codebook.

One sealed token costs 141 bytes per head at K4V4, 109 at K4V2 and 77 at K2V2, against 512 in BF16 (4.41, 3.41
and 2.41 bits per value including scales and block means). The sink (first 128 tokens) and window (newest 256)
stay in BF16 (`frame.py`).

## Python modules

| File | Contents |
|---|---|
| `rotation.py` | RHT matrix per (head dimension, seed); `rotate`, `unrotate` |
| `codebook.py` | Loads the bundled 1,024-entry BF16 codebook (`data/codebook_L10_bf16.bin`, SHA-256 checked); `build_codebook` rebuilds it from its definition |
| `codec.py` | K4V4 codec: INT4 block mean, 4-bit residual encode/decode (`seal_blocks`, `dequant_blocks`, `seal_tokens`, `dequant_tokens`) |
| `codec2.py`, `codec3.py` | 2-bit V (K4V2) and 2-bit K (K2V2) residual codecs on the same codebook and block mean |
| `pack.py` | Packs trellis symbols into the 32-bit words the kernels read |
| `bits.py` | Bits per value, bytes per token per head, and per-request store size |
| `frame.py` | Sink / sealed middle / window layout of a context |
| `trellis.py` | Chooses the Viterbi backend (CUDA encoders, or the PyTorch reference) |
| `trellis_ref.py` | Exact tail-biting Viterbi search in PyTorch for any width from 1 to 8 bits (slow, runs on CPU) |
| `bench/` | Builds kernel inputs of a given batch and context for the kernel sweep |

## CUDA kernels

`csrc/` holds the fused decode-attention kernels (`k4v4_decode.cu`, `k4v2_decode.cu`, `k2v2_decode.cu`) and the
prefill Viterbi encoders (`encode_k4.cu`, `encode_2bit.cu`). The decode kernel reads the BF16 sink and window and the
sealed codes in one pass: it reconstructs each value in registers from a codebook lookup in shared memory, adds the
block mean as one term per block, and merges all three regions with one online softmax. No decompressed KV is
written to HBM. A wide merge (`SEALKV_REDUCE_WIDE=1`, default) speeds up small batches.

`kernels/` compiles them on first use with `torch.utils.cpp_extension` (target `sm_90a`, CUDA 12.8) and exposes
Python entry points:

```python
from sealkv.codebook import load_codebook
from sealkv.kernels import k4v4

cb = load_codebook().to("cuda").contiguous()
# q, kh/vh (BF16 sink), kt/vt (BF16 window), and a sealed middle from k4v4.pack_sealkv_middle(...)
out = k4v4.sealkv_decode(q, kh, vh, kc, ks, vc, vs, kt, vt, mean, cb)
```

Build everything ahead of time with `python -m sealkv.kernels.build --all` (a few minutes). The default build
compiles several kernel configurations and autotunes among them at first use; `SEALKV_CFG` pins one.

The default kernel configurations use about 227 KB of shared memory per block, the H100 limit.

| Variable | Effect |
|---|---|
| `SEALKV_NVCC_CCBIN` | Host compiler for `nvcc`. If unset, `g++-14`, `g++-13`, `g++-12`, then `g++` (only if version 14 or older) are tried; newer compilers are refused unless `SEALKV_ALLOW_ANY_CCBIN=1` |
| `SEALKV_GENCODE` | `nvcc` target flags (default `sm_90a`) |
| `SEALKV_SKIP_CUDA_CHECK` | Skip the CUDA 12.8 version check |
| `SEALKV_CACHE_DIR` | Build cache root when `TORCH_EXTENSIONS_DIR` is unset (default `~/.cache/sealkv/torch_extensions/<torch>`) |
| `SEALKV_BUILD_VERBOSE` | Print compiler commands and `ptxas` output |
| `SEALKV_K4V4_DEFS`, `SEALKV_K4V2_DEFS`, `SEALKV_K2V2_DEFS` | Extra `-D` flags, e.g. `-DSEALKV_ONLY_DEFAULT_CFG` for a fast single-configuration build |
