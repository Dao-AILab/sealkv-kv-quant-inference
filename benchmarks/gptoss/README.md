# GPT-OSS

SealKV K4V4 on GPT-OSS-20B and GPT-OSS-120B (head dimension 64, 4.52 bits/value): AIME-25, GPQA-Diamond, RULER
NIAH at 16K and 32K, and KL divergence from BF16 on WikiText-2.

## Run

Check the configuration without loading a model:

```bash
python -m benchmarks.gptoss.kld_gptoss --dry-run --model openai/gpt-oss-20b
```

Smoke test (two samples):

```bash
python -m benchmarks.gptoss.dispatch --model openai/gpt-oss-20b --gpus 0 --arms bf16,sealkv \
    --tasks aime25 --out outputs/gptoss/smoke --extra "--n-repeats 1 --limit 2"
python -m benchmarks.gptoss.summarize outputs/gptoss/smoke --out outputs/gptoss/smoke_summary.json
```

Full run (defaults: 8 samples per AIME-25 problem, 4 per GPQA-Diamond question, 100 NIAH prompts per length):

```bash
python -m benchmarks.gptoss.dispatch --model openai/gpt-oss-20b --gpus 0 --arms bf16,sealkv \
    --tasks aime25,gpqa,niah16k,niah32k --out outputs/gptoss/gpt-oss-20b
python -m benchmarks.gptoss.summarize outputs/gptoss/gpt-oss-20b --out outputs/gptoss/gpt-oss-20b/summary.json
python -m benchmarks.gptoss.kld_gptoss --model openai/gpt-oss-20b \
    --wikitext outputs/data/wikitext2/wiki.test.raw --chunks 32 --out outputs/gptoss/kld_20b.json
```

`dispatch.py` drains its GPUs one after another; for parallel GPUs start one process per GPU with the same `--out`
(claims are `flock`-protected). `worker.py --seed` seeds sampling (unseeded by default).

## Results

From the paper: accuracy (%) and KL divergence from BF16.

| Model | Method | Bits | AIME-25 | GPQA-D | KLD | NIAH 16K | NIAH 32K |
|---|---|---:|---:|---:|---:|---:|---:|
| GPT-OSS-20B | BF16 | 16.00 | 89.2 | 73.0 | 0.000 | 96.6 | 86.6 |
| GPT-OSS-20B | SealKV K4V4 | 4.52 | 90.8 | 73.0 | 0.047 | 95.0 | 86.0 |
| GPT-OSS-120B | BF16 | 16.00 | 95.0 | 80.3 | 0.000 | 99.0 | 83.9 |
| GPT-OSS-120B | SealKV K4V4 | 4.52 | 94.2 | 80.4 | 0.088 | 98.0 | 83.0 |
