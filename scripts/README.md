# Scripts

From a fresh checkout to a tested install:

```bash
bash scripts/install_cuda.sh --prefix /path/to/cuda-12.8 --with-sanitizer    # if CUDA 12.8 is not installed
bash scripts/setup_env.sh --venv .venv --cuda-home /path/to/cuda-12.8 --exact
source env.sh
python scripts/fetch_models.py --models qwen3-0.6b
scripts/run_tests.sh cpu
CUDA_VISIBLE_DEVICES=0 scripts/run_tests.sh required
```

| Script | What it does |
|---|---|
| `install_cuda.sh` | Assembles a CUDA 12.8 toolkit from NVIDIA's redistributable archives (SHA-256 checked, no root needed); `--with-sanitizer` adds compute-sanitizer |
| `setup_env.sh` | Creates a `uv` venv, installs the pinned requirements and this repository in editable mode, writes `env.sh` |
| `fetch_models.py` | Downloads model weights at pinned snapshot revisions into the Hugging Face cache (`--list` shows them) |
| `run_tests.sh` | Runs one test tier (see [tests/README.md](../tests/README.md)) |
| `run_sanitizer.sh` | Runs compute-sanitizer (memcheck, initcheck, synccheck, racecheck) over the kernels |

Every script prints its options with `--help`.

`setup_env.sh` stops on purpose if `nvcc` is not CUDA 12.8, if no host compiler with major version 14 or lower is
found, or if vLLM does not report FlashAttention 3 (a silent fallback to FlashAttention 2 changes results).
`--exact` installs `requirements/lock-core.txt`, the full pinned environment, with `--no-deps`; without it,
`requirements/core.txt` pins only direct dependencies. Set `HF_HOME` to a large disk before `fetch_models.py`.

The other files in `requirements/` are separate environments for the benchmarks whose dependencies conflict with
vLLM: `longbench-score.txt`, `swebench.txt`, `tau2.txt`. `cuda-toolkit.txt` lists the CUDA archives and their hashes.
