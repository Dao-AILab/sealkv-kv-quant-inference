# Multi-turn agentic benchmarks

In agentic tasks the model runs in a loop, calling tools and reading their output, so its KV cache grows over
dozens or hundreds of turns. Two benchmarks, both with Qwen3-Coder-30B-A3B as the agent:

- [SWE-bench Verified](swebench/README.md): fix a real GitHub issue inside a Docker container; scored by the
  official harness on all 500 instances.
- [τ²-bench](tau2/README.md) airline and retail: handle a customer-support conversation with a simulated user
  (Qwen3-32B) and a set of tools.

Four KV-cache arms are defined: `bf16`, and SealKV `k4v4`, `k4v2` and `k2v2`, all served through
`python -m sealkv_vllm.serve` with the same engine settings. Sampling is not seeded, so a rerun matches in
aggregate, not instance for instance.

## Results

From the paper. Accuracy (%) with uncertainties; τ²: pass rate. Bold: best compressed score.

| Method | Bits/value | SWE-bench Verified | τ²-bench airline | τ²-bench retail |
|---|---:|---:|---:|---:|
| BF16 | 16.00 | 23.2 ± 1.9 | 43.0 ± 5.0 | 35.4 ± 0.9 |
| SAW-INT4 | 4.25 | 21.8 ± 1.8 | 36.5 ± 4.1 | 35.2 ± 3.8 |
| NVFP4 | 4.50 | 18.6 ± 1.7 | 34.5 ± 6.6 | 33.1 ± 3.8 |
| **SealKV K2V2** | 2.41 | 22.4 ± 1.6 | 35.5 ± 3.4 | 35.1 ± 2.6 |
| **SealKV K4V2** | 3.41 | **23.4 ± 1.7** | 38.0 ± 2.3 | **36.4 ± 2.9** |
| **SealKV K4V4** | 4.41 | 22.6 ± 1.9 | **42.5 ± 4.7** | 35.5 ± 3.4 |

No compressed setting differs significantly from BF16 on either τ² domain (paired exact McNemar), and every
SealKV setting beats NVFP4 on all three benchmarks.
