# Third-party code, models and data

SealKV's own code is licensed under Apache-2.0 (`LICENSE`). This file lists every file in the repository that is
vendored from, or derived from, another project, and every external repository, model or dataset that a script
fetches. Vendored and derived files keep their original licence headers and attribution; the Apache-2.0 notices
they require are collected in `NOTICE`. Fetched items are downloaded at a pinned version by the named script and are
never part of the repository. For items marked "not stated", the upstream page gives no licence; check the terms before use.

"How it enters" means: vendored (a copy of upstream files, with the local modifications listed), derived (our code
adapted from upstream code, with the changes listed), patch (a diff that a setup script applies to a fetched
checkout), fetched (downloaded by a script at a pinned version; nothing of it is in the repository).

## Code in the repository

| component | upstream | version or commit | licence | how it enters | local modifications | location |
|---|---|---|---|---|---|---|
| LongBench prediction prompts and metrics | github.com/THUDM/LongBench | commit 2e00731 | MIT | vendored | listed in the folder README | `benchmarks/longbench/vendor/` |
| RULER needle-in-a-haystack data generation | lm-evaluation-harness RULER task (github.com/EleutherAI/lm-evaluation-harness), which carries files from github.com/NVIDIA/RULER | not pinned (path `lm_eval/tasks/ruler/`) | MIT (lm-evaluation-harness); Apache-2.0 (`prepare_niah.py`, header kept) | vendored, minimal import closure | listed in `benchmarks/ruler/README.md` | `benchmarks/ruler/` |
| MATH answer parser | Qwen2.5-Math `evaluation/parser.py` (github.com/QwenLM/Qwen2.5-Math), itself adapted from ToRA and math-evaluation-harness | not pinned | MIT (the `evaluation/LICENSE` file of the upstream repository) | derived | behavioural changes listed in the file header | `benchmarks/graders/math_answer.py` |
| GPQA prompt template | github.com/openai/simple-evals | not pinned | MIT | derived | listed in the file header | `benchmarks/graders/gpqa.py` |
| attention forward bodies of `Qwen3Attention`, `Qwen3MoeAttention` and GPT-OSS `OAIAttention` | github.com/vllm-project/vllm | v0.16.0 | Apache-2.0 | derived | changed to apply the `sealkv_hf` simulated KV-cache quantizer; listed in the file headers | `sealkv_hf/vllm_stream.py`, `sealkv_hf/gptoss_hook.py` |
| tau2-bench judge-configuration patch | github.com/sierra-research/tau2-bench | fc0055dc4e0a316c3f83133267fbd6faaa770992 (v1.0.1) | MIT | patch | reads the natural-language judge model, endpoint and key from environment variables and turns the judge's thinking mode off | `agentic/tau2/patches/` |
| vLLM ROCm build compatibility | github.com/vllm-project/vllm | v0.16.0 | Apache-2.0 | patch | use C++20/HIP20 and the HIP 7.16 half atomic overload | `scripts/rocm/vllm-0.16.0-rocm10.patch` |

## Repositories fetched by scripts

| component | upstream | version or commit | licence | fetched by |
|---|---|---|---|---|
| vLLM ROCm runtime | github.com/vllm-project/vllm | 89a77b10846fd96273cce78d86d2556ea582d26e (v0.16.0) | Apache-2.0 | `scripts/rocm/setup.sh` |
| AgentStop scaffold (SWE-bench agent) | github.com/brave-experiments/AgentStop | 9625cb10d2add5d628e9bdc02538837f4f3fbf12 | MIT | `agentic/swebench/setup_agent_env.sh` |
| SWE-bench harness | github.com/SWE-bench/SWE-bench | f7bbbb2ccdf479001d6467c9e34af59e44a840f9 (v4.1.0 plus fix #518) | MIT | `agentic/swebench/setup_agent_env.sh` |
| tau2-bench | github.com/sierra-research/tau2-bench | fc0055dc4e0a316c3f83133267fbd6faaa770992 | MIT | `agentic/tau2/setup_tau2.sh` |
| CUDA 12.8 compiler, runtime, CCCL headers and compute-sanitizer | NVIDIA redistributable archives, developer.download.nvidia.com/compute/cuda/redist/ | pinned with SHA-256 in `requirements/cuda-toolkit.txt` | NVIDIA's licence shipped in each archive | `scripts/install_cuda.sh` |

Python packages are installed from PyPI at the versions in `requirements/` and keep their own licences.

## Models fetched by scripts

All are downloaded by `scripts/fetch_models.py` at pinned snapshot revisions (listed by
`python scripts/fetch_models.py --list`).

| model | licence (model card) | used for |
|---|---|---|
| Qwen/Qwen3-4B, Qwen/Qwen3-8B, Qwen/Qwen3-14B | Apache-2.0 | accuracy and efficiency results |
| Qwen/Qwen3-32B | Apache-2.0 | tau2-bench user simulator |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | Apache-2.0 | agentic benchmarks |
| openai/gpt-oss-20b, openai/gpt-oss-120b | Apache-2.0 | GPT-OSS results |
| Qwen/Qwen3-0.6B | Apache-2.0 | small smoke tests |

## Datasets fetched by scripts

| dataset | source | licence | fetched by |
|---|---|---|---|
| AIME 2025, AIME 2026 | huggingface.co/datasets/math-ai/aime25, math-ai/aime26 | Apache-2.0 (dataset card) | `benchmarks/data/fetch_data.py` |
| MATH-500 | huggingface.co/datasets/HuggingFaceH4/MATH-500 | not stated on the dataset card | `benchmarks/data/fetch_data.py` |
| HumanEval | huggingface.co/datasets/openai/openai_humaneval | MIT (dataset card) | `benchmarks/data/fetch_data.py` |
| GPQA-Diamond | the simple-evals CSV of GPQA (the GPQA dataset card, Idavidrein/gpqa, states CC-BY-4.0) | CC-BY-4.0 | `benchmarks/data/fetch_data.py` |
| Paul Graham essays (needle-in-a-haystack filler text) | huggingface.co/datasets/baber/paul_graham_essays | not stated on the dataset card | `benchmarks/data/fetch_data.py` |
| NLTK `punkt_tab` | github.com/nltk/nltk_data | Apache-2.0 (repository) | `benchmarks/data/fetch_data.py` |
| LongBench `data.zip` | THUDM/LongBench dataset repository on the Hugging Face hub | not stated on the dataset card; the code repository is MIT | `benchmarks/data/fetch_data.py` |
| WikiText-2 raw test split | `wikitext-2-raw-v1.zip` of github.com/ggml-org/ci | not stated on the ggml-org/ci mirror repository | `benchmarks/kld/fetch_wikitext2.py` |
| SWE-bench Verified | huggingface.co/datasets/SWE-bench/SWE-bench_Verified | not stated on the dataset card | `agentic/swebench/` scripts |
| tau2-bench airline and retail domains | inside the tau2-bench checkout | MIT (repository) | `agentic/tau2/setup_tau2.sh` |
