# Reasoning, coding and retrieval on Qwen3

Six tasks on Qwen3-4B, -8B and -14B, BF16 versus SealKV K2V2, K3V3, K4V2 and K4V4.

| Task | Items | Default passes | Graded by |
|---|---:|---:|---|
| AIME-25, AIME-26 | 30 each | 8 | `graders/aime.py`, at generation time |
| GPQA-Diamond | 198 | 4 | `graders/gpqa.py`, at generation time |
| MATH-500 | 500 | 4 | `graders/math_eq.py`, in `score.py` |
| HumanEval | 164 | 4 | `graders/humaneval_exec.py`, in `score.py` |
| NIAH (RULER `niah_multikey_2`, 32,768 tokens) | 100 | 1 | `ruler/common_utils.py`, at generation time |

Sampling for every task and arm: temperature 0.6, top-p 0.95, top-k 20, thinking on, at most 32,768 generated
tokens, `max_model_len` 33,792. NIAH decodes greedily, 128 tokens. A response that hits the token cap is graded
as it is (usually wrong). SealKV keeps a 128-token sink and a 256-token window in BF16 and seals 16-token blocks.

## Run

```bash
python benchmarks/data/fetch_data.py --all --root outputs/data

python -m benchmarks.qwen3_tasks.make_jobs --models 8B --arms bf16,k4v4 --tasks aime25,gpqa \
    --out outputs/qwen3_tasks/jobs.jsonl
python -m benchmarks.qwen3_tasks.run_jobs --jobs outputs/qwen3_tasks/jobs.jsonl \
    --out outputs/qwen3_tasks/results --data-root outputs/data --gpus 0
python -m benchmarks.qwen3_tasks.score --results outputs/qwen3_tasks/results \
    --out outputs/qwen3_tasks/cells.json
```

- `make_jobs.py` writes one JSON line per worker run. Without `--models/--arms/--tasks` it builds the full grid
  (3 models x 5 arms x 6 tasks). `--passes N --num-problems M` shrinks it to a smoke test.
- `run_jobs.py` drains the list on the listed GPUs. Several processes can drain one list: claims are
  `flock`-protected, finished jobs are skipped and a failed job is retried once.
- `score.py` grades everything and writes `accs`, `n`, `mean` and `sd` (sample standard deviation over passes)
  per `model|arm|task`, and prints each six-task mean.

Each worker in `workers/` (`aime.py`, `gpqa.py`, `math500.py`, `humaneval.py`, `niah.py`) can also run alone:

- `--arm bf16|k2v2|k3v3|k4v2|k4v4`, or `--kv sealkv:k{K}v{V}` for other widths and sink/window settings.
- `--engine plugin` (default) runs the served vLLM plugin with the fused kernels and CUDA graphs; it supports
  K4V4, K4V2 and K2V2. `--engine hf` runs the `sealkv_hf` simulated quantizer, which supports any width,
  including K3V3.
- `--seed S` seeds sampling (pass `p` uses `S + p`); unseeded by default.
- Before writing results, every worker checks that the quantizer actually ran. A SealKV arm that sealed nothing
  is an error.

## Results

Accuracy (%) from the paper; subscripts are standard deviations across passes.

| Qwen3 | Method | Bits | GPQA-D | HumanEval | AIME-25 | AIME-26 | MATH-500 | NIAH | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B | BF16 | 16.00 | 55.18 ± 1.33 | 95.43 ± 0.61 | 67.92 ± 7.33 | 62.92 ± 7.65 | 93.75 ± 0.66 | 94.00 | 78.20 |
| 4B | SealKV K2V2 | 2.41 | 54.04 ± 1.75 | 94.05 ± 1.15 | 62.92 ± 5.47 | 66.67 ± 4.71 | 93.65 ± 0.19 | 75.00 | 74.39 |
| 4B | SealKV K3V3 | 3.41 | 53.41 ± 3.12 | 94.51 ± 0.86 | 65.00 ± 6.90 | 66.25 ± 3.30 | 93.45 ± 0.72 | 98.00 | 78.44 |
| 4B | SealKV K4V2 | 3.41 | 54.29 ± 0.65 | 94.36 ± 0.77 | 66.25 ± 6.77 | 63.33 ± 5.04 | 93.85 ± 0.47 | 97.00 | 78.18 |
| 4B | SealKV K4V4 | 4.41 | 54.67 ± 1.99 | 94.36 ± 0.58 | 65.00 ± 3.98 | 62.50 ± 6.11 | 94.20 ± 0.43 | 99.00 | 78.29 |
| 8B | BF16 | 16.00 | 60.35 ± 1.05 | 92.53 ± 0.77 | 68.75 ± 4.96 | 65.00 ± 5.35 | 94.45 ± 0.25 | 99.00 | 80.01 |
| 8B | SealKV K2V2 | 2.41 | 60.35 ± 1.87 | 93.14 ± 2.13 | 62.50 ± 7.72 | 67.92 ± 5.02 | 94.05 ± 0.25 | 88.00 | 77.66 |
| 8B | SealKV K3V3 | 3.41 | 58.46 ± 1.04 | 92.53 ± 1.04 | 65.00 ± 7.35 | 67.50 ± 3.45 | 94.15 ± 0.50 | 100.00 | 79.61 |
| 8B | SealKV K4V2 | 3.41 | 60.73 ± 1.39 | 91.92 ± 1.04 | 65.42 ± 3.96 | 67.50 ± 4.96 | 94.40 ± 0.49 | 99.00 | 79.83 |
| 8B | SealKV K4V4 | 4.41 | 60.23 ± 3.83 | 92.99 ± 1.61 | 66.67 ± 5.63 | 65.00 ± 6.11 | 93.60 ± 0.33 | 98.00 | 79.42 |
| 14B | BF16 | 16.00 | 61.74 ± 1.95 | 96.95 ± 0.86 | 67.08 ± 5.76 | 72.08 ± 2.48 | 94.25 ± 0.19 | 99.00 | 81.85 |
| 14B | SealKV K2V2 | 2.41 | 62.75 ± 0.64 | 97.10 ± 1.04 | 66.25 ± 6.53 | 70.42 ± 6.03 | 94.35 ± 0.50 | 98.00 | 81.48 |
| 14B | SealKV K3V3 | 3.41 | 62.25 ± 2.59 | 96.65 ± 0.35 | 68.75 ± 3.54 | 72.50 ± 5.27 | 94.40 ± 0.23 | 100.00 | 82.42 |
| 14B | SealKV K4V2 | 3.41 | 61.87 ± 1.96 | 96.95 ± 1.22 | 70.00 ± 6.17 | 70.42 ± 4.52 | 94.50 ± 0.26 | 100.00 | 82.29 |
| 14B | SealKV K4V4 | 4.41 | 62.75 ± 3.38 | 96.19 ± 0.77 | 70.83 ± 3.88 | 72.08 ± 7.11 | 94.35 ± 0.30 | 99.00 | 82.53 |
