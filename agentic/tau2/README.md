# τ²-bench airline and retail

Runs the τ²-bench agent (Qwen3-Coder-30B-A3B, one GPU per worker) against a Qwen3-32B user simulator served in
BF16 with tensor parallelism 2, for each KV-cache arm. Airline has 50 tasks and retail 114; each task runs 4 trials
by default, at most 300 steps per episode.

## Run

```bash
bash agentic/tau2/setup_tau2.sh --venv /path/to/venv-tau2      # clones tau2-bench at a pinned commit, applies the patch

TAU2_RES=/path/to/results TAU2_REPO=agentic/tau2/upstream/tau2-bench \
  /path/to/venv-tau2/bin/python agentic/tau2/make_queue.py --domain airline

TAU2_RES=... TAU2_VLLM_PY=/path/to/vllm-venv/bin/python TAU2_HF_HOME=/path/to/hf-cache \
  bash agentic/tau2/launch.sh --domain airline

TAU2_RES=... /path/to/venv-tau2/bin/python agentic/tau2/status.py --domain airline
/path/to/venv-tau2/bin/python agentic/tau2/analyze.py --domain airline \
  --sims-dir agentic/tau2/upstream/tau2-bench/data/simulations --out /path/to/out
```

`make_queue.py` writes one unit per task per arm plus a 10-task gate unit per arm. Workers run BF16 first; a gate
that fails writes a `.fail` file under `$TAU2_RES/gates/<domain>/` and blocks that arm until it is cleared.
`analyze.py` prints pass^1 to pass^4 (τ²'s formula), average reward, executed-episode counts and a paired exact
McNemar test of each arm against BF16; episodes that did not execute count as failures.

`launch.sh` options: `--agent-gpus`, `--usersim-gpus`, `--usersim-tp`, `--usersim-max-len`. With fewer GPUs you can
run the user simulator at TP=1 with a shorter context (`--usersim-tp 1 --usersim-max-len 8192`), which changes
the protocol. `MODE=usersim` or `MODE=workers` starts only the user simulator or only the workers.

`patches/tau2_nl_judge_env.patch` lets environment variables redirect τ²'s natural-language assertion judge to a
local server: `TAU2_NL_JUDGE_MODEL`, `TAU2_NL_JUDGE_API_BASE`, `TAU2_NL_JUDGE_API_KEY`. With none set, τ²-bench
behaves as upstream.
