# RULER needle-in-a-haystack data

The data generation and scoring needed for RULER's `niah_multikey_2` task: needle sentences with random key/value
pairs are placed in a haystack, the model is asked for one key's value, and `string_match_all` scores the fraction
of expected values found in the answer.

```python
from benchmarks.ruler.niah_utils import niah_multikey_2
ds = niah_multikey_2(max_seq_lengths=[32768], tokenizer="Qwen/Qwen3-8B",
                     pretrained="Qwen/Qwen3-8B", num_samples=100)
```

`benchmarks/qwen3_tasks/workers/niah.py` is the usual entry point. Requires `wonderwords`, `nltk`, `datasets` and
`transformers`; no GPU.

## Source

| File | Upstream | License |
|---|---|---|
| `prepare_niah.py` | NVIDIA RULER, via the RULER task of lm-evaluation-harness | Apache-2.0 (header kept) |
| `niah_utils.py` | lm-evaluation-harness `lm_eval/tasks/ruler/` | MIT |
| `common_utils.py` | lm-evaluation-harness `lm_eval/tasks/ruler/` | MIT |

Local changes: imports made relative, the automatic NLTK download removed, and the Paul Graham essay dataset is
read through `benchmarks/data/loader.py` at a pinned revision instead of an unpinned `load_dataset` call.
