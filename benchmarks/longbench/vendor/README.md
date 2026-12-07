# Vendored LongBench code

From the LongBench code repository, `github.com/THUDM/LongBench`, commit `2e00731` (MIT, `LICENSE`):

- `metrics.py`: the official metric functions, unmodified.
- `dataset2prompt.json`, `dataset2maxlen.json`: per-task prompt templates and generation budgets, unmodified.
- `pred.py`: a short excerpt of the original prompt construction (middle truncation, chat template), kept for
  attribution; `build_prompts.py` implements the same logic.

The benchmark data (`data.zip`) comes from the LongBench dataset repository on the Hugging Face Hub and is
downloaded by `benchmarks/data/fetch_data.py`. `metrics.py` imports `jieba`, `fuzzywuzzy` and `rouge`; install
them with `pip install -r benchmarks/longbench/requirements.txt`.
