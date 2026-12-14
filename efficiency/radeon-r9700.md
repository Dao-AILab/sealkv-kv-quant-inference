# Qwen3-8B on Radeon AI PRO R9700

At 64K, native HIP K4V4, K4V2 and K2V2 reached **1.60×, 2.20×, 2.93×** the BF16 decode throughput on R9700 at batches 2, 3 and 5. The BF16 baseline used batch 1.

## Grouped attention regression

Commit `2e97194` computes the key block-mean dot product separately from the token residual. For values
it multiplies the shared block mean by the FP32 softmax mass of the tile and accumulates the residual
separately. It also masks the K/V fragment for tokens past the sequence length before matrix multiplication.

The shipped codebook can represent distinct residuals that disappear when added to a mean of 96 and rounded
to BF16. The key regression checks that attention distinguishes those tokens. The value regression gives
two blocks opposite means and equal probability mass so their residual remains observable in the output.
Two tail cases fill unused sink and ring rows with NaN and infinity. The HIP and Triton reference backends
both mask those rows before loading K/V. All four cases run against independent FP32 attention for K4V4,
K4V2 and K2V2 in both split and unsplit modes on R9700.

The HIP block-mean tests intercept invalid calls before the raw-pointer launch. They vary dtype, shape,
stride, row count and backing storage for each of `x_rows`, `base`, `u` and `mus`. A valid prompt slice
with a nonzero storage offset and a larger group stride matches the codec bit for bit. The same test
checks that a stepped row view and a negative block count are rejected.

The same 69 tests ran on an R9700 with the code from `d4c8506` and with the buffer checks and Triton
masks applied. All 12 reference padding cases reproduced NaN outputs on `d4c8506`.

| R9700 regression | Passed at `d4c8506` | Passed after fixes |
|---|---:|---:|
| HIP block-mean buffers and prompt slice | 0/21 | 21/21 |
| Triton reference sink and ring padding | 0/12 | 12/12 |
| HIP sink and ring padding | 12/12 | 12/12 |
| Key and value residuals across both backends | 24/24 | 24/24 |

```bash
python -m pytest -q tests/test_native_hip.py -k 'block_mean_residual or grouped_block_means_and_tail'
```

## WikiText-2 after the correction

Qwen3-8B on R9700 scored the same 4,094 token predictions used in the original measurement. Each of two
4,096-token chunks received a 2,048-token prefill followed by teacher-forced decode in eager vLLM at
batch two. All runs use the same saved BF16 log-probabilities (PPL 10.34185). Lower PPL indicates a
higher likelihood for the observed tokens. A fresh BF16 control gave zero mean KL against the saved reference.
Rerunning the reference Radeon backend reproduced the three reference PPL values shown below.

| KV | Radeon reference PPL | Original HIP PPL (`02b1054`) | Corrected HIP PPL (`2e97194`) | Corrected top-1 agreement with BF16 |
|---|---:|---:|---:|---:|
| K4V4 | 10.31894 | 10.34748 | 10.32161 | 98.46% |
| K4V2 | 10.39386 | 10.38075 | 10.37007 | 97.48% |
| K2V2 | 10.52465 | 10.51563 | 10.53087 | 95.68% |

For K4V4 the gap to the reference backend fell from +0.02854 to +0.00267 on these chunks.
[PPL, mean KL and top-1 results](serving/results/radeon-r9700-wikitext2.csv) ·
[Reproduce the quality comparison](../scripts/rocm/README.md#quality-graph-and-pool-checks)

## Decode throughput after the correction

The rerun covers batch one and the batch sizes with the highest published decode throughput at `02b1054`.
For each context all four configurations used the same physical R9700. Each point completed three
alternating 104/616-token pairs with full output counts and zero scheduler preemptions. Throughput is
`512 × batch / (median(t616) − median(t104))`. The original batch sweep appears below.

| KV | 16K B1 tok/s | 16K tok/s (batch) | vs BF16 B6 | 64K B1 tok/s | 64K tok/s (batch) | vs BF16 B1 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 30.17 | 119.72 (6) | 1.00× | 23.11 | 23.11 (1) | 1.00× |
| K4V4 | 28.15 | 227.63 (19) | 1.90× | 23.36 | 36.96 (2) | 1.60× |
| K4V2 | 28.27 | 264.73 (24) | 2.21× | 24.65 | 50.83 (3) | 2.20× |
| K2V2 | 28.42 | 280.66 (34) | 2.34× | 24.20 | 67.79 (5) | 2.93× |

At batch one the three compressed caches reached 0.93–0.94× BF16 at 16K and 1.01–1.07× at 64K.
At 64K all three single-request ranges overlapped the BF16 range across the three paired repeats.
[Per-repetition wall times, including 64-output end-to-end runs](serving/results/radeon-r9700-grouped-fix.csv)

Taking the median of the three within-pair differences gives 64K ratios of 1.62×, 2.15×, 2.86× for K4V4, K4V2 and K2V2. Each compressed configuration at its published peak batch exceeded every BF16 repeat.

To rerun a row, use the model and ROCm environment below. This example measures 64K K4V4 at batch
two. Set `--n` to one for the corresponding single-request run. Use `--kbits 4 --vbits 2` or
`--kbits 2 --vbits 2` for the other widths. For BF16 use `--no-plugin` and omit both bit flags.
At 64K the BF16 measurement also used `--bf16-cache-blocks 4201`. At 16K use `--prompt-tokens 15768`
and omit `--yarn-factor`.

```bash
unset SEALKV_KBITS SEALKV_VBITS
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export SEALKV_RADEON_BACKEND=hip SEALKV_ENC_CTX=64 SEALKV_ENC2_CTX=64 SEALKV_POOL_BYTES_PER_TOK=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
python -m efficiency.serving.sweep_512 --model "$MODEL" --gpu-util .99 --audit-residency \
  --prompt-tokens 64920 --yarn-factor 4 --plugin --kbits 4 --vbits 4 --n 2 --reps 3
```

## Original throughput sweep at 02b1054

Each row is relative to BF16 on the same physical card and at the same context length. The peak is the
highest observed across the confirmed batches. The last column includes prefill and 64 generated tokens,
with each configuration at its fastest confirmed batch for that metric. The raw CSV contains the wall
times for every confirmed long/short pair and all hot 64-token measurements. [Per-repetition timings](serving/results/radeon-r9700.csv)

| Context | KV | Max resident batch | B1 decode tok/s | Peak batch | Peak decode tok/s | Peak / BF16 | Peak 64-output end-to-end / BF16 |
|---|---|---:|---:|---:|---:|---:|---:|
| 16K | BF16 | 6 | 34.58 | 6 | 117.73 | 1.00× | 1.00× |
| 16K | K4V4 | 20 | 27.53 | 19 | 205.43 | 1.74× | 1.17× |
| 16K | K4V2 | 25 | 28.13 | 24 | 239.07 | 2.03× | 1.05× |
| 16K | K2V2 | 35 | 27.93 | 34 | 247.65 | 2.10× | 0.97× |
| 64K | BF16 | 1 | 23.23 | 1 | 23.23 | 1.00× | 1.00× |
| 64K | K4V4 | 2 | 24.61 | 2 | 37.63 | 1.62× | 2.02× |
| 64K | K4V2 | 3 | 22.88 | 3 | 48.45 | 2.09× | 1.91× |
| 64K | K2V2 | 5 | 26.85 | 5 | 57.32 | 2.47× | 1.81× |

- **Workload.** BF16 weights, vLLM 0.16.0, TP1 with graph capture, exact encoding, full-history attention,
  prefix caching and chunked prefill disabled. The 16K and 64K workloads had 15,336 and 63,144 input tokens
  and reached 15,952 and 63,760 tokens at the end of the long generation. The latter used YaRN factor 4.
  All timed arms used 0.99 GPU memory utilization and expandable segments. The compressed pool used its
  sink, middle and ring layout including a dummy slot. The BF16 arm used vLLM's own attention and allocator.
- **Decode calculation.** Each candidate peak and its immediate resident neighbor used three pairs of 104- and
  616-token generations. Short/long order alternated. Each request returned the requested output count, all
  requests ran concurrently and the scheduler reported zero preemptions. The table uses
  `512 × batch / (median(t616) − median(t104))`. Computing the difference *within* each pair first and then
  taking the median gives peak ratios of 1.76×, 2.05×, 2.14× at 16K and 1.64×, 2.11×, 2.50× at 64K.
  At 64K even the slowest of the three paired peak rates exceeded the fastest BF16 repeat in each width.
- **64K baseline sensitivity.** The initial BF16 auto-profile allocated 4,201 KV blocks (9.23 GiB).
  A later profile assigned 4,430, leaving too little memory for prefill. The table's B1 run replayed the
  4,201-block allocation. B2 used automatic allocation and could not hold both requests. Using the earlier
  automatic BF16 measurement of 24.26 tok/s as the denominator for the paired peak rates gives
  1.54×, 1.98× and 2.35×.
- **16K memory limit.** K2V2 B35 failed once with a GPU memory fault in a vLLM MLP kernel after the allocator
  reported zero free bytes. A fresh process on the same card finished all three pairs. B34 completed all
  pairs and reached 247.65 tok/s. The supplementary BF16 B6 hot 64-output measurements used 5,982 blocks
  after automatic prefill allocation failed. The BF16 B6 decode timings used the original automatic allocation.
- **Short generations.** At 16K, single-request decode was roughly 0.8× BF16 across the three widths.
  K2V2's fastest 64-output end-to-end run was 0.97× BF16 even though sustained batch decode reached 2.10×.
  Prompt attention and KV encoding both contribute to the end-to-end times.

## Numerical and integration coverage

The K4, K2 and V2 encoders produced bit-identical packed codes to the existing implementation over 65,536
rows per layout. Cross-read/write tests exercise both pool implementations. Independent FP32 attention
tests cover GQA ratios 1–8, discontiguous slots, sink/ring boundaries, empty partials and graph replay.

After the buffer and padding fixes the ROCm test environment passed 227 CPU tests and 172 operator tests
(68 Hopper-specific cases skipped). Each width passed 37 pool and service integration tests (one skipped per width). A project
environment using the trimmed ROCm requirements served a Qwen3-0.6B HTTP completion. In the original qualification, Qwen3-0.6B ran in eager and graph modes, and Qwen3-8B graph generation passed
at TP1 and TP2 for all three widths. Each TP2 rank owned four KV heads across 36 layers.
Two processes built and loaded the installed wheel against one empty cache and replayed graphs on
non-default streams. [Test and build commands](../scripts/rocm/README.md)

## Reproduce the throughput sweep

Use the [ROCm environment and pinned model](../scripts/rocm/README.md#quality-graph-and-pool-checks).
The measurements used Linux, ROCm 10.1.0, HIP 7.16.26385, Python 3.13.13, Torch 2.14.0+rocm10.1.0,
Triton 3.8.0, vLLM 0.16.0 and Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`.
Use a single idle R9700 per context and a fresh output directory. The runner saves per-batch logs,
screening results, the first failed batch, and each timed pair. The two generation columns in the CSV
use seconds for the whole batch. The 64-output column contains separate hot runs, including rows at
batches selected only for end-to-end timing.

```bash
export OUT="$(mktemp -d)" SEALKV_ENC_CTX=64 SEALKV_ENC2_CTX=64
export VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
for context in 16k 64k; do
  dir="$OUT/$context"
  for arm in bf16 k4v4 k4v2 k2v2; do
    flags=()
    if [[ "$context/$arm" == "64k/bf16" ]]; then flags=(--b1-bf16-blocks 4201); fi
    python -m efficiency.serving.radeon_native_matrix --context "$context" --arm "$arm" \
      --model "$MODEL" --output "$dir" "${flags[@]}"
  done
  python -m efficiency.serving.radeon_native_report \
    "$dir"/"$context"-{bf16,k4v4,k4v2,k2v2}.json --output "$dir/summary.json"
done
```
