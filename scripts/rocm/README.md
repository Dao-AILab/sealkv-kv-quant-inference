# SealKV on Radeon AI PRO R9700

The native HIP backend supports Linux, gfx1201, BF16 weights, 128-dimensional heads, and K4V4, K4V2 and K2V2.
It handles exact Viterbi encoding, prefill cache writes, incremental sealing, rotation and compressed decode attention.
Four queries sharing one KV head use RDNA4 BF16 WMMA. Other integer GQA ratios from 1 to 8 use wave32 direct attention.
Prompt attention uses causal PyTorch SDPA. See the [R9700 measurements](../../efficiency/radeon-r9700.md).

## Build and test

Start in the repository root with a visible R9700 and a ROCm development environment. The tested stack was ROCm 10.1.0
with hipcc and ROCm headers under `/opt/rocm`, HIP 7.16.26385, Python 3.13.13, PyTorch 2.14.0+rocm10.1.0 and Triton 3.8.0.
The setup script checks the installed framework and GPU, builds four vLLM 0.16.0 extension targets against that Torch
ABI, installs SealKV, and warms the kernels. It fetches a pinned vLLM checkout and Python dependencies. If supplying
the Triton kernel sources locally, set `TRITON_KERNELS_SRC_DIR` to the `python/triton_kernels/triton_kernels` directory.

The Python 3.13 wheel accepts the installed Torch and Triton versions. The ROCm setup pins the tested
pair in `scripts/rocm/requirements-foundation.txt` alongside the direct requirements for building vLLM,
running Qwen and serving the OpenAI-compatible API in this foundation. Pip resolves their dependencies.

```bash
export HIP_VISIBLE_DEVICES=0  # choose an available gfx1201 device
export RUN_DIR="$(mktemp -d)"
bash scripts/rocm/setup.sh "$RUN_DIR"

export PATH="$RUN_DIR/env/bin:$PATH"
export PYTHONPATH="$RUN_DIR/extra:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_PRELOAD="/opt/rocm/lib/libamd_smi.so${LD_PRELOAD:+:$LD_PRELOAD}"
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton" TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/torch"
export PYTORCH_ROCM_ARCH=gfx1201
python -m sealkv.kernels.build --all
bash scripts/rocm/test.sh "$RUN_DIR"
bash scripts/rocm/qualify-wheel.sh "$RUN_DIR/wheel-test"
```

gfx1201 selects native HIP by default. Set `SEALKV_RADEON_BACKEND=hip` to require that backend,
`hip-direct` for the direct FP32 decode comparison, or `reference` for Triton attention and the hipified encoder.
Set `SEALKV_ENC_CTX=64 SEALKV_ENC2_CTX=64` for the exact encoding configuration used in the measurements.
The packaged HIP sources compile on first use. Separate framework, architecture and compiler builds have separate cache keys.

## Serve a model

```bash
python scripts/fetch_models.py --models qwen3-0.6b
SEALKV_KBITS=4 SEALKV_VBITS=4 SEALKV_WRAP_ALLOW_EAGER=1 \
  python -m sealkv_vllm.serve --kv sealkv --model Qwen/Qwen3-0.6B \
  --served-model-name sealkv-r9700 --dtype bfloat16 --enforce-eager \
  --max-model-len 4160 --max-num-seqs 2 --host 127.0.0.1 --port 8000
```

From another shell, send a short completion request.

```bash
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sealkv-r9700","prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

## Quality, graph and pool checks

Use the pinned Qwen3-8B snapshot for performance and quality comparisons. The following example starts a fresh
process per cache configuration and compares teacher-forced logits against BF16. For two-card graph generation,
select two available devices, set `VLLM_WORKER_MULTIPROC_METHOD=spawn`, omit `--kl-dir` and pass
`--tp 2 --graphs --batches 1 4 --lengths 1024`. The JSONL includes each rank's pool and local KV head count.

```bash
python scripts/fetch_models.py --models qwen3-8b
export MODEL="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", local_files_only=True))')"
export OUT="$(mktemp -d)" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=4
for arm in bf16 k4v4 k4v2 k2v2; do
  python -m efficiency.serving.radeon_qualify --arm "$arm" --model "$MODEL" \
    --lengths 1024 --batches 1 4 --kl-dir "$OUT/kl" --output "$OUT/$arm.jsonl"
done
python benchmarks/kld/fetch_wikitext2.py --root "$OUT/data"
for arm in bf16 k4v4 k4v2 k2v2; do
  flag=--ref
  if [[ "$arm" == bf16 ]]; then flag=--save-ref; fi
  python benchmarks/kld/served_kld.py --arm "$arm" --model "$MODEL" \
    --wikitext "$OUT/data/wikitext2/wiki.test.raw" --n-chunks 2 --batch 2 \
    --prompt-len 2048 --gpu-util .65 --enforce-eager "$flag" "$OUT/wiki-ref" --out "$OUT/wiki-result"
done
```

For incremental cache and slot-reuse checks, pass `--graphs --mixed --lengths 1024 --batches 1 2` to
`radeon_qualify`. The [benchmark report](../../efficiency/radeon-r9700.md#reproduce-the-throughput-sweep)
gives the complete 16K and 64K throughput sweep.
