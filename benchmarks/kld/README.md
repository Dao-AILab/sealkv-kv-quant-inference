# KL divergence on WikiText-2

How much does a compressed KV cache change the model's next-token distribution? For each position we compute
KL(P_BF16 ‖ P_quant), teacher-forced over the same text.

Protocol: Qwen3-8B, WikiText-2 test split, 32 non-overlapping chunks of 4,096 tokens. The first half of each chunk
fills the cache; positions 2,048-4,094 are scored (65,504 positions in total). Each chunk is fed in 16-token
pieces through a growing cache, so the quantizer seals blocks exactly as it would during decoding; the BF16
reference uses the same schedule. SealKV keeps the first 128 tokens (sink) and the newest 256 tokens (window) in
BF16 and seals every older 16-token block once.

## Run

```bash
python benchmarks/kld/fetch_wikitext2.py          # writes ~/.cache/sealkv/data/wikitext2/wiki.test.raw, hash-checked

# quick check: first arm of a preset, 2 chunks, small model
python benchmarks/kld/run_kld.py --preset widths --model Qwen/Qwen3-0.6B --n-chunks 2 --first-only --out outputs/kld_smoke

# full measurement on Qwen3-8B (one H100)
python benchmarks/kld/run_kld.py --preset widths --model Qwen/Qwen3-8B --out outputs/kld --gpu 0
```

`run_kld.py` writes one JSON per arm (`mean_kld`, its standard error, median and percentiles, perplexity of both
passes, top-1 agreement) and skips arms whose JSON already exists unless you pass `--force`. `--arms A,B` runs a
subset. Keep `--n-ctx 4096`: shorter chunks understate long-context error. One 32-chunk arm on Qwen3-8B takes
about 15-25 minutes on an H100.

| Preset | Arms |
|---|---|
| `widths` | SealKV at 2, 3 (K3V3), 4 and 6 bits with an NVFP4 block mean, and the exact served codec at 4 bits |
| `kvgrid` | Asymmetric K/V widths in {2, 3, 4} |
| `components` | {CPTC, INT} x {RHT, no rotation} x {2, 4} bits |
| `meanprec` | Block mean stored in FP32, NVFP8 or NVFP4, at 2/4/6 bits |
| `exact` | The served codec (`sealkv.codec`), K = V = 4 |

`run_kld.py` uses the `sealkv_hf` quantizer, so it can run any width; widths 3 and 6 use a slower PyTorch Viterbi
search, widths 2 and 4 the CUDA encoders.

### Through the vLLM plugin

`served_kld.py` measures the same KL through the served path: the `sealkv_vllm` plugin, CUDA graphs and the fused
decode kernels. Each chunk is one request, teacher-forced through decode; the reference is a BF16 run of the same
vLLM build.

```bash
python benchmarks/kld/served_kld.py --arm bf16 --save-ref outputs/served_kld/ref --prompt-len 128
python benchmarks/kld/served_kld.py --arm k4v4 --ref outputs/served_kld/ref --prompt-len 128
```

`--prompt-len 128` prefills only the sink and decodes everything else, which matches `run_kld.py`'s schedule. A
longer prompt length computes that part of the context with exact attention and only stores it compressed, so it
gives a lower KL.

## Results

Qwen3-8B, WikiText-2. SealKV reaches 1.6e-3 at about 4.41 bits/value and 1.9e-2 at 2.41 bits/value; SAW-INT4
reaches 3.3e-3 at 4.25 bits, NVFP4 1.34e-2 at 4.50 bits, and calibrated OSCAR 3.8e-2 at 3 bits. With RHT and
BMS, CPTC has about 1.5x lower four-bit KL than scalar INT at the same rate.

![KL divergence on WikiText-2](../../assets/results_kl.png)
