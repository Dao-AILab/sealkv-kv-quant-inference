# LongBench

Six LongBench QA tasks on Qwen3-4B, -8B and -14B, scored with F1: MultiFieldQA-en, NarrativeQA, Qasper
(single-document QA), 2WikiMultihopQA, HotpotQA (multi-document QA) and TriviaQA (few-shot).

## Run

A two-sample smoke test on Qwen3-0.6B:

```bash
python benchmarks/data/fetch_data.py longbench_data --root outputs/data
python -m benchmarks.longbench.build_prompts --models Qwen/Qwen3-0.6B --tasks qasper \
    --data-root outputs/data --out outputs/longbench/prompts_smoke
python -m benchmarks.longbench.worker --arm k4v4 --task qasper --model Qwen/Qwen3-0.6B \
    --prompts outputs/longbench/prompts_smoke/qasper.jsonl --limit 2 \
    --output outputs/longbench/out_smoke/Qwen3-0.6B/k4v4/qasper.s0of1.jsonl
```

The full grid (one job per model x arm x task):

```bash
python -m benchmarks.longbench.build_prompts --data-root outputs/data --out benchmarks/longbench/prompts
python -m benchmarks.longbench.make_jobs --out outputs/longbench/jobs.jsonl
python -m benchmarks.longbench.run_jobs --jobs outputs/longbench/jobs.jsonl --out outputs/longbench/out --gpus 0
python -m benchmarks.longbench.score --results outputs/longbench/out --out outputs/longbench/cells.json
```

`run_jobs.py` drains its GPUs one after another; for parallel GPUs start one process per GPU on the same job list
(claims are `flock`-protected). `build_prompts.py` checks every prompt against `prompt_hashes.json`, and
`status.py` shows progress. The metric code in `vendor/` comes from the LongBench repository (MIT).

## Results

F1 (%) from the paper.

| Qwen3 | Method | Bits | MFQA | NrtQA | Qasper | 2Wiki | HotpotQA | TriviaQA | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B | BF16 | 16.00 | 54.35 | 27.26 | 43.12 | 44.74 | 55.72 | 88.76 | 52.33 |
| 4B | SealKV K2V2 | 2.41 | 51.03 | 24.46 | 42.19 | 42.05 | 52.67 | 87.94 | 50.06 |
| 4B | SealKV K4V2 | 3.41 | 51.96 | 27.43 | 42.86 | 42.86 | 55.93 | 89.55 | 51.77 |
| 4B | SealKV K4V4 | 4.41 | 54.42 | 26.73 | 44.39 | 44.82 | 55.09 | 88.76 | 52.37 |
| 8B | BF16 | 16.00 | 53.75 | 27.09 | 48.22 | 42.45 | 59.12 | 90.71 | 53.56 |
| 8B | SealKV K2V2 | 2.41 | 52.96 | 27.14 | 43.96 | 39.87 | 56.39 | 90.36 | 51.78 |
| 8B | SealKV K4V2 | 3.41 | 53.25 | 27.56 | 47.13 | 42.36 | 60.06 | 90.16 | 53.42 |
| 8B | SealKV K4V4 | 4.41 | 54.11 | 27.99 | 48.17 | 43.20 | 58.89 | 90.71 | 53.85 |
| 14B | BF16 | 16.00 | 52.75 | 28.29 | 45.76 | 54.43 | 63.55 | 92.00 | 56.13 |
| 14B | SealKV K2V2 | 2.41 | 53.67 | 28.01 | 45.17 | 50.76 | 61.29 | 91.21 | 55.02 |
| 14B | SealKV K4V2 | 3.41 | 53.31 | 29.95 | 45.26 | 53.65 | 63.53 | 92.65 | 56.39 |
| 14B | SealKV K4V4 | 4.41 | 52.41 | 28.11 | 45.80 | 54.65 | 62.87 | 92.25 | 56.02 |
