# SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference

**Paper:** [arXiv:2612.02036](https://arxiv.org/abs/2612.02036)

**With Computed Permutation Trellis Coding (CPTC), SealKV brings 3.5x KV cache cut and lossless performance not only on GPUs but also upcoming Trainium4 🔥🔥**

![SealKV serving 16 concurrent requests where BF16 fits 4](assets/serving_demo.gif)

*Qwen3-8B with 64K-token prompts on one H100, replayed at recorded speed. BF16 fits 4 requests; SealKV K4V4
fits 16 and generates 2.9x the tokens in the same 20 seconds. [Full-resolution video](assets/serving_demo.mp4).*

SealKV compresses the key-value (KV) cache of decoder LLMs to 2-4 bits per value without any calibration, and
makes decoding faster, not just smaller. It ships fused CUDA attention kernels that read the compressed cache
directly and a vLLM 0.16 plugin, so you can serve a model with it end to end.

![SealKV overview, accuracy and throughput](assets/intro_win.png)

*SealKV (K2V2, K4V2, K4V4) versus low-bit KV-cache baselines on Qwen3-8B. (a) Block-sealed KV cache; RHT, BMS
and per-token scaling; fused on-chip attention. (b) Mean accuracy change from BF16 versus bits/value. (c) Peak
end-to-end decode throughput at 64K context.*

- **Lossless at 3 and 4 bits, best at 2 bits.** K3V3, K4V2 and K4V4 stay within 0.7 points of BF16 on a
  six-task mean (reasoning, coding, retrieval) for Qwen3-4B, -8B and -14B. K2V2 cuts KV memory 6.6x and is
  the most accurate two-bit method we evaluated.
- **Faster serving.** In vLLM on one H100, peak decode throughput at 64K context is 2.81x BF16 at 4 bits and
  3.44x at 2 bits.
- **No calibration.** Nothing is fitted to the model or the data.

`KxVy` names a setting by its payload widths: `x` bits per key value, `y` bits per value value. Reported
bits/value include scales and block-mean metadata (K4V4 = 4.41, K4V2 and K3V3 = 3.41, K2V2 = 2.41).

On Radeon AI PRO R9700 (gfx1201), the native HIP backend supports K4V4, K4V2 and K2V2.
See the [ROCm setup and serving guide](scripts/rocm/README.md) and [R9700 throughput measurements](efficiency/radeon-r9700.md).

## How it works

Each attention head's cache has three regions: the first 128 tokens (sink) and the most recent 256 tokens
(window) stay in BF16, and everything in between is *sealed*: compressed once, in 16-token blocks, after all of
a block's tokens have arrived.

1. **Rotate and center.** Keys and values are rotated with a randomized Hadamard transform (RHT). Rotation
   spreads outlier channels but cannot remove a per-channel offset that neighboring tokens share, so each sealed
   block subtracts its per-channel mean once (block-mean subtraction, BMS) and scales each token.
2. **Trellis-code the rest.** The residual is coded with CPTC, a trellis code: a Viterbi search picks the
   bitstream for a whole 128-value token jointly, and each value is read from a short window of that bitstream.
   A short window (L = 10) keeps the search cheap enough to run online and the codebook small enough to live
   on chip.
3. **Attend without decompressing.** The fused kernel reconstructs values in registers inside attention, adds
   the block mean as one term per block, and never writes a decompressed cache back to HBM.

## Installation

CUDA requirements: one NVIDIA H100 (`sm_90a`) for the kernels, encoders and vLLM plugin; CUDA 12.8 with a host
compiler no newer than g++-14; Python 3.12 (installed by `uv`). The codec reference and the graders run on a CPU.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                                   # if uv is not installed
bash scripts/install_cuda.sh --prefix /path/to/cuda-12.8 --with-sanitizer           # if CUDA 12.8 is not installed
bash scripts/setup_env.sh --venv .venv --cuda-home /path/to/cuda-12.8 --exact
source env.sh
python scripts/fetch_models.py --models qwen3-0.6b
scripts/run_tests.sh cpu
CUDA_VISIBLE_DEVICES=0 scripts/run_tests.sh required
```

`scripts/fetch_models.py` downloads pinned model snapshots into the Hugging Face cache (`--list` shows them).
Set `HF_HOME` to a large disk first if your home partition is small. See [scripts/README.md](scripts/README.md)
for every flag.

## Quick start

Serve Qwen3-8B with a SealKV cache and send a request:

```bash
python -m sealkv_vllm.serve --kv sealkv --model Qwen/Qwen3-8B \
    --max-model-len 16384 --max-num-seqs 8 --port 8000 &
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model": "Qwen/Qwen3-8B", "prompt": "The capital of France is", "max_tokens": 8}'
```

`SEALKV_KBITS` / `SEALKV_VBITS` pick the width (K4V4 by default). Offline use through `vllm.LLM` and every
engine option are described in [sealkv_vllm/README.md](sealkv_vllm/README.md).

Seal one 16-token block with the codec:

```python
import torch
from sealkv import codebook, codec

cb = codebook.load_codebook()
k = torch.randn(1, 16, 128)
sealed = codec.seal_blocks(k, cb)
print(sealed["codes"].shape, sealed["scale"].shape)
```

## Results

### Accuracy on reasoning, coding and retrieval

![Six-task mean accuracy versus bits/value](assets/results_pareto.png)

*Six-task mean accuracy (GPQA-D, HumanEval, AIME-25, AIME-26, MATH-500, 32K multi-key NIAH) versus bits/value
on Qwen3-4B, -8B and -14B. Triangles mark methods below the plotted range.*

K3V3, K4V2 and K4V4 stay within 0.7 points of BF16 at every model size and above every compressed baseline;
both three-bit settings use 3.41 bits/value, a 4.7x memory reduction. K2V2 uses 2.41 bits/value (6.6x) and
loses 3.81, 2.35 and 0.37 points on the three models, while beating calibration-free KIVI (3.00 bits/value) on
every model and calibrated OSCAR on Qwen3-8B by 2.73 points.

### KL divergence

![KL divergence on WikiText-2](assets/results_kl.png)

*KL divergence from BF16 on WikiText-2, Qwen3-8B. SealKV forms the Pareto frontier; shaded: worse than SealKV.*

At about 4.41 bits/value SealKV reaches a KL divergence of 1.6e-3, versus 3.3e-3 for SAW-INT4 at 4.25 bits and
1.34e-2 for NVFP4 at 4.50 bits. At 2.41 bits/value it reaches 1.9e-2, below calibrated OSCAR's 3.8e-2 at 3 bits.

### Multi-turn agentic tasks

Qwen3-Coder-30B-A3B, accuracy in %; subscripts are uncertainties. Bold: best compressed score.

| Method | Bits/value | SWE-bench Verified | τ²-bench airline | τ²-bench retail |
|---|---:|---:|---:|---:|
| BF16 | 16.00 | 23.2 ± 1.9 | 43.0 ± 5.0 | 35.4 ± 0.9 |
| SAW-INT4 | 4.25 | 21.8 ± 1.8 | 36.5 ± 4.1 | 35.2 ± 3.8 |
| NVFP4 | 4.50 | 18.6 ± 1.7 | 34.5 ± 6.6 | 33.1 ± 3.8 |
| **SealKV K2V2** | 2.41 | 22.4 ± 1.6 | 35.5 ± 3.4 | 35.1 ± 2.6 |
| **SealKV K4V2** | 3.41 | **23.4 ± 1.7** | 38.0 ± 2.3 | **36.4 ± 2.9** |
| **SealKV K4V4** | 4.41 | 22.6 ± 1.9 | **42.5 ± 4.7** | 35.5 ± 3.4 |

K4V4 scores 22.6 / 42.5 / 35.5 against BF16's 23.2 / 43.0 / 35.4, with 3.6x less KV-cache memory. No
compressed setting differs significantly from BF16 on either τ² domain, and every SealKV setting beats NVFP4 on
all three benchmarks.

### Kernel and serving speed

![Kernel and serving speedups on H100](assets/results_efficiency.png)

*Qwen3-8B on one H100. (a, b) Attention speedup over BF16 FlashAttention-3; hatched bars project FA3 where the
BF16 cache exceeds HBM. (c, d) Decode throughput versus batch size; BF16's KV pool is full past the dashed line.
(e) Peak decode throughput relative to BF16 with FA3.*

At batch 32 the fused kernels are 2.1-2.3x faster than BF16 FlashAttention-3 at 4K context and 2.5-2.9x from
16K to 1M. Served end to end in vLLM, peak decode throughput relative to BF16 is 2.35 / 2.47 / 2.81x (K4V4),
2.53 / 2.92 / 3.08x (K4V2) and 2.65 / 3.10 / 3.44x (K2V2) at 16K / 32K / 64K context.

## Reproducing the results

| What | Where |
|---|---|
| Six-task accuracy (AIME, GPQA-D, MATH-500, HumanEval, NIAH) | [benchmarks/qwen3_tasks](benchmarks/qwen3_tasks/README.md) |
| KL divergence on WikiText-2 | [benchmarks/kld](benchmarks/kld/README.md) |
| SWE-bench Verified, τ²-bench | [agentic](agentic/README.md) |
| GPT-OSS, LongBench, RULER | [benchmarks](benchmarks/README.md) |
| Kernel speed, serving throughput, prefill | [efficiency](efficiency/README.md) |

## Repository layout

| Folder | Contents |
|---|---|
| `sealkv/` | Codec: rotation, codebook, block mean, packing, trellis search, bit accounting |
| `sealkv/csrc/`, `sealkv/kernels/` | Fused decode-attention kernels and prefill Viterbi encoders (CUDA and Radeon gfx1201) |
| `sealkv_vllm/` | vLLM 0.16 plugin and `serve` wrapper |
| `sealkv_hf/` | Simulated (fake-quant) quantizer in PyTorch for quick algorithm experiments |
| `benchmarks/` | Accuracy benchmarks: reasoning, retrieval, LongBench, GPT-OSS, KL divergence |
| `agentic/` | SWE-bench Verified and τ²-bench drivers |
| `efficiency/` | Kernel sweep, serving throughput and prefill benchmarks |
| `tests/` | Unit, kernel, plugin and live-engine tests |
| `scripts/` | Environment setup, model download, test runner |

## Future work

- **The Hopper bottleneck.** On H100, the kernels reconstruct each value with a shared-memory table lookup.
  Fewer payload bits cut HBM traffic but not the number of lookups, so the speedup flattens below 4 bits instead
  of growing with the compression ratio.
- **Trainium4.** AWS Trainium4 supports the CPTC datatype natively, which removes the software lookup and lets
  speedups track the bit width much more closely.
- **NVIDIA Rubin.** We are deploying SealKV on NVIDIA Rubin, using its 3-bit lookup-table support.

## License

Apache-2.0 ([LICENSE](LICENSE)). Third-party components and their licenses are listed in
[THIRD_PARTY.md](THIRD_PARTY.md); Apache-2.0 notices are in [NOTICE](NOTICE).

## Citation

If you use SealKV, please cite the paper ([arXiv:2612.02036](https://arxiv.org/abs/2612.02036)):

```bibtex
@misc{yang2026sealkv,
  title         = {SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference},
  author        = {Lijie Yang and Tri Dao and Ravi Netravali and Rajarshi Saha and Muhammed Fatih Bal{\i}n},
  year          = {2026},
  eprint        = {2612.02036},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.02036}
}
```
