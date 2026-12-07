# SWE-bench Verified

Serves the agent model under each KV-cache arm and runs the AgentStop scaffold on all 500 SWE-bench Verified
instances, then scores the patches with the official harness.

Requirements: one H100 per worker; Docker with room for up to 500 images (about 1.2 GB each); `uv` or
`python3.12` on `PATH`. Run `docker login` first: anonymous Docker Hub pulls are limited to about 100 per 6 hours,
and an image that fails to pull at scoring time turns into an error, not a resolved/unresolved verdict.

## Run

```bash
# 1. environments, model and prompts
bash agentic/swebench/setup_agent_env.sh --venv /path/to/venv-swebench-agent
SWEBV_HF_HOME=/path/to/hf-cache python3 agentic/swebench/download_model.py
SWEBV_ROOT=/path/to/run SWEBV_HF_HOME=/path/to/hf-cache \
  /path/to/venv-swebench-agent/bin/python agentic/swebench/prep_manifest.py

# 2. check every prerequisite (prints PASS/FAIL per check)
SWEBV_ROOT=/path/to/run SWEBV_VLLM_PY=/path/to/vllm-venv/bin/python \
  SWEBV_AGSTOP_PY=/path/to/venv-swebench-agent/bin/python SWEBV_HF_HOME=/path/to/hf-cache GPUS=0,1 \
  bash agentic/swebench/preflight.sh

# 3. launch one worker per GPU (same variables as above)
SWEBV_ROOT=... SWEBV_VLLM_PY=... SWEBV_AGSTOP_PY=... SWEBV_HF_HOME=... GPUS=0,1 bash agentic/swebench/launch.sh

# 4. watch, score, tabulate
bash agentic/swebench/status.sh
bash agentic/swebench/score_arm.sh k4v4 k4v4_all500
python3 agentic/swebench/swebench_table.py --report bf16=/path/bf16_all500.json --report k4v4=/path/k4v4_all500.json
```

Each GPU walks the arms in order (`bf16`, `k4v4`, `k4v2`, `k2v2`): it starts that arm's server, runs its share of
the instances, stops the server and moves on. A finished instance writes `{outdir}/{idx}/prediction.json`, and
reruns skip instances that already have one. An instance can run for up to 2 hours.

`swebench_table.py` prints the resolved rate per arm and a paired exact McNemar test against BF16 over the
instances decided in both arms. Several reports for one arm are merged; for each instance the last report that
decided it wins, so a re-score of failed pulls overrides only those instances.

| File | Role |
|---|---|
| `arms.py` | Server command and environment for each arm |
| `manifest.json` | The 500 instances: index, instance id and scoring image |
| `setup_agent_env.sh` | Clones SWE-bench (commit `f7bbbb2`, v4.1.0 plus upstream fix #518) and AgentStop at pinned commits and builds the venv |
| `prep_manifest.py` | Writes one prompt per instance and checks it against `manifest.json` |
| `plan_shards.py`, `gpu_worker.py`, `launch.sh` | Shard the pending instances and run one worker per GPU |
| `autoscale.py` | Alternative scheduler for many GPUs |
| `status.sh`, `stop.sh` | Progress and clean shutdown |

All paths come from environment variables (`SWEBV_ROOT`, `SWEBV_VLLM_PY`, `SWEBV_AGSTOP_PY`, `SWEBV_HF_HOME`,
`SWEBV_PROMPT_BASE`, `SWEBV_MODEL`, `SWEBV_MODEL_REVISION`) or flags (`gpu_worker.py --gpu --port --arms`,
`launch.sh`'s `GPUS`, `ARMS`, `START`, `END`).
