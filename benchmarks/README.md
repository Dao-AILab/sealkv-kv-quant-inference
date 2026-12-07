# Accuracy benchmarks

Does the model still get the right answer with a compressed KV cache? Every benchmark here runs the same prompts
and sampling settings for BF16 and each SealKV width; only the KV cache changes.

| Folder | What it runs |
|---|---|
| [qwen3_tasks](qwen3_tasks/README.md) | AIME-25, AIME-26, GPQA-Diamond, MATH-500, HumanEval and 32K multi-key NIAH on Qwen3-4B/8B/14B |
| [kld](kld/README.md) | Next-token KL divergence from BF16 on WikiText-2 |
| [longbench](longbench/README.md) | Six LongBench QA tasks |
| [gptoss](gptoss/README.md) | AIME-25, GPQA-Diamond, NIAH and KL divergence on GPT-OSS-20B/120B |
| [ruler](ruler/README.md) | RULER needle-in-a-haystack data generation used by the NIAH tasks |
| `graders/` | Answer extraction and grading shared by all tasks |
| `data/` | Pinned dataset download (`fetch_data.py`) and the offline loader the workers use |

Install the evaluation extras with `pip install -e .[eval,vllm]`. Generation needs one H100; grading and scoring
run on a CPU.

## Data

Workers never touch the network. Download every pinned dataset once:

```bash
python benchmarks/data/fetch_data.py --list                       # show the entries
python benchmarks/data/fetch_data.py --all --root outputs/data     # download and hash-check all of them
```

Each benchmark folder keeps its own `datasets.json` manifest. `fetch_data.py` writes `<root>/MANIFEST.json` with
each file's hash, and `data/loader.py` re-checks the hash on every read. To reuse a file you already have, set
`SEALKV_DATA_LOCAL_<NAME>` (upper-case, non-alphanumerics replaced by `_`), e.g.
`SEALKV_DATA_LOCAL_GPQA_DIAMOND=/path/to/gpqa_diamond.csv`. Point every worker's `--data-root` at the same `--root`.

## Grading

Extractors take the most specific pattern first and, among its matches, the last one, so a response that
considers "B" and then settles on "C" is graded on C. An answer that cannot be extracted counts as wrong.

- `aime.py`: last `\boxed{int}`, with an `Answer: <int>` fallback.
- `gpqa.py`: the OpenAI simple-evals prompt and a last-match A/B/C/D extractor.
- `math_answer.py`, `math_eq.py`: boxed-answer extraction, string normalization, then a `latex2sympy2` numeric
  check. `math_eq.py` resets `latex2sympy2`'s global parser state around every comparison.
- `humaneval_exec.py`: runs the extracted code against the task's unit test in a subprocess with a timeout. This
  is not a security sandbox; run untrusted models inside a container or VM.

`gpqa.py` follows OpenAI simple-evals (MIT). `math_answer.py` is derived from Qwen2.5-Math's `evaluation/parser.py`
(MIT). See [THIRD_PARTY.md](../THIRD_PARTY.md).
