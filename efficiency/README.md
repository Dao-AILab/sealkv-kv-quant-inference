# Efficiency benchmarks

Qwen3-8B on one H100. Three measurements:

| Folder | What it measures |
|---|---|
| `kernel_sweep/` | Fused decode-attention kernel time versus BF16 FlashAttention-3, over context length and batch size |
| `serving/` | Decode throughput of a vLLM server per batch size and context, and prefill / end-to-end time |
| `prefill/` | Prefill Viterbi encoder throughput and the quality of the faster one-pass encoder |

Lock the GPU clock or leave the GPU otherwise idle while timing; another process on the same GPU invalidates a
point.

## Kernel sweep

```bash
python efficiency/kernel_sweep/kernel_sweep.py --check --out outputs/check.jsonl   # correctness, seconds
bash efficiency/kernel_sweep/run_grid.sh 0 --out outputs/kernel_grid.jsonl          # full grid, a few hours
```

`kernel_sweep.py` times each (context `--S`, batch `--B`) shape with CUDA-graph replays and appends one JSON row
per shape to `--out` (resumable). `--kernels` picks the widths, `--iters` / `--reps` set the number of samples, and
`--max-bytes` skips shapes whose BF16 cache would not fit. `--legacy-mode` uses the single-warp merge kernel instead
of the default wide merge, which is faster at small batch.

## Serving throughput

```bash
bash efficiency/serving/run_point.sh k4v4 32 0 --context 16k          # one (arm, batch, context) point
bash efficiency/serving/run_grid.sh 0 --contexts 16k,32k,64k --arms bf16,k4v4,k4v2,k2v2 --out outputs/serving
```

Each point starts a fresh engine and prints one `SWEEP {json}` line with decode tokens/s. `bf16` is the same vLLM
build without the plugin. The protocol in `sweep_512.py`:

- Decode time is isolated by differencing two generations of `--gbase` and `--gbase + 512` tokens. `--gbase` must
  be at least the batch size, so both legs include the same prefill ramp.
- `ignore_eos=True` with an exact token-count check, explicit CUDA-graph capture sizes, chunked prefill and prefix
  caching off.
- The KV pool must hold every request at full length; otherwise the point is marked `capacity_ok=0`.
- At 64K the YaRN factor is 4 (`--context 64k` sets it).

`run_grid.sh` walks a batch-size ladder per (context, arm) and stops when the engine runs out of capacity.

Prefill time and end-to-end throughput with prefill included:

```bash
python efficiency/serving/e2e_prefill.py --arm k4v4 --mode prefill --prompt-tokens 64920 --yarn-factor 4 --n 8
python efficiency/serving/e2e_prefill.py --arm k4v4 --mode e2e --prompt-tokens 15768 --gen 16384 --yarn-factor 4
```

`--mode prefill` times B prompts with one output token each (at B = 1 this is the time to first token).
`--mode e2e` generates exactly `--gen` tokens per request and reports B x gen / wall time, prefill included; the
batch defaults to the largest that fits in 95% of device memory.

### KV capacity for mixed context lengths

Estimate the KV tensors reserved for a single batch on CPU, without starting vLLM.
Pass the current context length of each active request, including generated tokens.
For example, with four slots on Qwen3-8B (36 layers, 8 KV heads, head dimension 128), run

```bash
python -m efficiency.serving.slot_capacity --max-model-len 65536 --max-num-seqs 4 --lengths 1024 4096 16384 65536
```

For each serving width, `reserved_bytes` includes the full pool and splits into four parts.

- `right_sized_bytes` sizes each active slot for its current length using `sealkv.bits.per_slot_bytes`.
- `active_slack_bytes` is the extra capacity from sizing those slots for `max_model_len`.
- `idle_bytes` covers unoccupied slots.
- `dummy_bytes` covers the extra slot for CUDA graph padding.

The comparison retains the fixed BF16 regions, alignment and guard rows in every active slot.
It excludes scratch buffers and vLLM bookkeeping. Actual GPU usage and the savings from a
different allocator require separate measurements.

### Replay a serving trace

Use a [worker trace](../sealkv_vllm/README.md#supported-configurations) or supply a JSONL file
with one array of scheduled context lengths per step. This example needs only Python.

```bash
printf '%s\n' '[128,385]' '[129,386]' '[130]' > lengths.jsonl
python -m efficiency.serving.slot_capacity --trace lengths.jsonl --max-model-len 8192 \
    --max-num-seqs 8 --page-tokens 32 --budget-mib 2048
```

The optional budget covers KV tensors only. Leave separate space for model weights, scratch
space, graphs, bookkeeping and allocator overhead. For the current fixed stores,
`max_fixed_seqs_in_budget` holds the context limit constant. Conversely, `fixed_context_cap`
holds concurrency constant and finds the largest length up to the configured limit that fits.
Zero means no feasible setting. Check any reduced limit against future prompt and generation
lengths as well as `max_observed_length`.

The other fields model a possible layout that pages only the compressed middle. The dense
regions stay allocated for every slot and the dummy retains its full allocation. Each scheduled
request needs pages through the row the sealer writes (length minus 354), with at least one
page for early writes. Page sizes must be multiples of 32 rows. An unscheduled request contributes
no middle pages. This assumes immediate reclamation and excludes page tables and prefix sharing.
The mean weights steps equally. The peak is the largest simultaneous demand in the trace.
The tool leaves allocation and the server configuration unchanged.

## Prefill encoders

```bash
python -m efficiency.prefill.encoder_bench --gpu 0
python -m efficiency.prefill.onepass_mse --gpu 0 --bits 4,2 --es 32,48
python -m efficiency.prefill.dump_layer_rows --gpu 0 --text-file DOC.txt --out rows.pt   # real rows for --rows
```

`encoder_bench.py` times the exact CUDA encoder and the one-pass variants on the same rows. `onepass_mse.py`
reports the one-pass encoders' residual MSE relative to the exact encoder.

## Results

The [Radeon AI PRO R9700 report](radeon-r9700.md) includes 16K and 64K results, per-repetition wall times and reproduction commands.

From the paper, Qwen3-8B on one H100. At batch 32 the fused kernels are 2.11-2.31x faster than BF16
FlashAttention-3 at 4K context and 2.53-2.89x from 16K to 1M. Peak decode throughput relative to BF16:

| Context | K4V4 | K4V2 | K2V2 |
|---|---:|---:|---:|
| 16K | 2.35x | 2.53x | 2.65x |
| 32K | 2.47x | 2.92x | 3.10x |
| 64K | 2.81x | 3.08x | 3.44x |

![Kernel and serving speedups on H100](../assets/results_efficiency.png)
