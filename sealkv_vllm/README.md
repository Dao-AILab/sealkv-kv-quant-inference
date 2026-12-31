# sealkv_vllm: the vLLM plugin

An in-process plugin for vLLM 0.16.0 that adds a `sealkv` KV-cache dtype and an attention backend that reads the
compressed cache directly with the fused CUDA kernels.

Each request gets its own fixed-size store: the first 128 tokens (sink) and the newest 256 tokens (window) stay in
BF16, and everything in between is sealed in 16-token blocks (rotated, block mean subtracted, trellis-coded).
Prefill writes the sink, window and sealed blocks in one pass. Each decode step rotates the new token into the
window, seals rows that left the window, and calls the fused kernel over the three regions. Nothing in the sealed
region is ever decompressed to memory.

## Requirements

vLLM 0.16.0 exactly (`pip install -e '.[vllm]'`) and an H100 (`sm_90a`). The plugin patches private vLLM internals,
so other vLLM versions are refused at install time. The CUDA kernels and encoders compile on first use.

## Serve

```bash
python -m sealkv_vllm.serve --kv sealkv --model Qwen/Qwen3-8B \
    --max-model-len 16384 --max-num-seqs 8 --port 8000
```

The wrapper installs the plugin in the API server and in vLLM's engine process, adds the required engine flags and
then hands the remaining arguments to vLLM's OpenAI-compatible server. On startup it prints three checks:
`plugin installed`, `ENGINE CONFIG OK` (the engine configuration is one this backend supports) and `MODEL OK` (every
attention layer runs `SealKVImpl`). If one is missing, startup failed instead of serving wrong output.

| Wrapper flag | Effect |
|---|---|
| `--kv sealkv` / `--kv bf16` | SealKV cache (default) or plain vLLM with the same script |
| `--sealkv-dry-run` | Print the resolved vLLM flags as JSON and exit, without a GPU |
| `--sealkv-pool-bytes-per-tok N` | Bytes per token declared to vLLM's (unused) paged pool; default 1 |
| `--legacy-mode` | Use the original kernel paths (see below) |

Pick the width with `SEALKV_KBITS` and `SEALKV_VBITS` (4/4, 4/2 or 2/2; default 4/4).

## Offline (`vllm.LLM`)

Install the plugin before building the engine, and do not touch CUDA before `LLM(...)`: vLLM then starts its
engine process with `spawn`, and that process does not have the plugin.

```python
import os
os.environ.setdefault("SEALKV_POOL_BYTES_PER_TOK", "1")   # read when sealkv_vllm is imported

import sealkv_vllm
sealkv_vllm.install()

from vllm import LLM, SamplingParams
mml, n = 16384, 8
llm = LLM(model="Qwen/Qwen3-8B", attention_backend="CUSTOM", kv_cache_dtype="sealkv",
          enable_prefix_caching=False, enable_chunked_prefill=False,
          max_model_len=mml, max_num_seqs=n,
          num_gpu_blocks_override=n * ((mml + 15) // 16) + 256,
          max_num_batched_tokens=mml + 64)
print(llm.generate(["The capital of France is"], SamplingParams(max_tokens=8))[0].outputs[0].text)
```

The backend keeps the KV in its own per-request stores, not in vLLM's paged pool.
`SEALKV_POOL_BYTES_PER_TOK=1` stops vLLM from allocating a full-size pool it never reads; size
`num_gpu_blocks_override` so the scheduler admits `max_num_seqs` requests at full length. The server wrapper does
both for you.

## Supported configurations

- H100 (`sm_90a`), head dimension 128, at most 8 query heads per KV head, decoder-only models.
- Widths with a fused kernel: K4V4, K4V2, K2V2.
- Refused at startup: prefix caching, chunked prefill, pipeline parallelism, speculative decoding. Tensor
  parallelism is untested.
- Fixed constants: sink 128 tokens, window 256 tokens, block 16 tokens (`sealkv.frame`).

Memory per request is `sealkv.bits.per_slot_bytes(max_model_len, kbits, vbits, n_layers, n_kv_heads)`: the
384-token BF16 sink and window plus the sealed middle (141 / 109 / 77 bytes per token per head for K4V4 / K4V2 /
K2V2, against 512 for BF16). `install()` and `ENGINE CONFIG OK` print the resulting pool size.

For a capacity study, set `SEALKV_LENGTH_TRACE=/path/to/run` before installing the plugin.
Each worker appends one JSON array of context lengths per nonempty scheduler step to
`/path/to/run.<pid>.jsonl`. Use a fresh prefix per run and replay one worker at a time.
Lengths come from the vLLM 0.16 CPU input batch after scheduling. The file contains no token
IDs, request IDs or text. Leave tracing off for timings because it writes on each step.
See [capacity replay](../efficiency/README.md#replay-a-serving-trace) for budget planning.

## CUDA graphs

After warm-up every decode step replays a captured CUDA graph, which never re-enters Python. Monkeypatches,
`SEALKV_SHADOW` checks or other Python-level changes made after capture have no effect on a replay; use
`--enforce-eager` for those (`SEALKV_WRAP_ALLOW_EAGER=1` with the server wrapper).

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `SEALKV_KBITS`, `SEALKV_VBITS` | 4, 4 | Key and value width |
| `SEALKV_POOL_BYTES_PER_TOK` | 1 (wrapper) | Bytes per token declared to vLLM's paged pool |
| `SEALKV_CFG` | autotuned | Pin the fused-kernel configuration, e.g. `32,2,12` |
| `SEALKV_LEGACY_MODE` | 0 | 1 selects the original kernel paths |
| `SEALKV_REDUCE_WIDE` | 1 | Wide small-batch merge in the decode kernel |
| `SEALKV_PREFILL_ATTN` | `fa3` | Prompt attention: `fa3` or `sdpa` |
| `SEALKV_FAST_SEAL`, `SEALKV_FAST_SEAL2` | 1 | Whole-layer prefill seal with the CUDA encoders |
| `SEALKV_DECROW_BATCH`, `SEALKV_MD_HOST_CACHE` | 1 | Fewer host round-trips per step |
| `SEALKV_CODEBOOK` | bundled | Path to another 1,024-entry BF16 trellis codebook |
| `SEALKV_GENCODE`, `SEALKV_SKIP_CUDA_CHECK`, `SEALKV_NVCC_CCBIN` | | Build target, CUDA version check and host compiler for the kernels |

`--legacy-mode` sets the six kernel-path variables above to their original values (single-warp merge, SDPA prompt
attention, chunked prefill seal, per-row decode, per-layer metadata copy). Outputs agree with the default within
numerical tolerance; the default is faster at small batch. A variable you set yourself always wins.

The kernel configuration is autotuned per process by timing on the GPU, so two separate processes can pick
different (equally valid) configurations and differ on exact logit ties. Pin `SEALKV_CFG` in every process when you
need bitwise-identical output across processes.

## Files

| File | Contents |
|---|---|
| `__init__.py` | `install()`: applies the patches, registers the backend and resolves the mode |
| `patch.py` | The in-process patches to vLLM 0.16 internals |
| `spec.py` | The KV-cache spec vLLM uses to size its bookkeeping pool |
| `backend.py` | Attention backend, per-request stores, prefill and decode paths, slot lifecycle |
| `rot_kernels.py`, `seal_kernels.py` | Triton kernels for rotation and decode-time sealing |
| `modes.py` | Default versus legacy kernel paths |
| `serve.py` | `python -m sealkv_vllm.serve` |
