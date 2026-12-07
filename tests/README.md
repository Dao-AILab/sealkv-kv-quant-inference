# Tests

Run them with `scripts/run_tests.sh TIER`, which picks the files for a tier and writes JUnit XML and a summary to
`test_reports/`:

```bash
CUDA_VISIBLE_DEVICES="" scripts/run_tests.sh cpu
CUDA_VISIBLE_DEVICES=0  scripts/run_tests.sh required      # cpu, gpu, plugin, hf, live-small
```

| Tier | Needs | Covers |
|---|---|---|
| `cpu` | nothing | codec reference, bit accounting, frame, graders, benchmark harness logic |
| `gpu` | H100, CUDA 12.8 | trellis encoders, decode kernels against a dense FP32 reference, golden digests |
| `plugin` | H100, vLLM 0.16 | the vLLM backend, once per width in its own process; the server wrapper dry run |
| `hf` | H100 | the `sealkv_hf` simulated quantizer |
| `live-small` | H100, Qwen3-0.6B weights | real engines at every width, then a short compute-sanitizer run |
| `live-8b`, `heavy` | H100, Qwen3-8B weights | longer live checks; selected only with `--heavy` |

To run one file with plain pytest, set the tier yourself so `conftest.py` skips modules the tier cannot import:

```bash
SEALKV_TEST_TIER=cpu CUDA_VISIBLE_DEVICES="" pytest -q tests/test_bits.py
```

| Folder | Contents |
|---|---|
| `tests/` | codec, kernel, encoder and plugin tests |
| `fixtures/` | golden SHA-256 digests, shapes and small slices of kernel and codec outputs (no raw arrays) |
| `reference/` | dense FP32 attention and Viterbi references the numerical tests compare against |
| `harness/` | benchmark and agentic script checks |
| `hf/` | `sealkv_hf` tests |
| `live/` | scripts that start a real vLLM engine with model weights |
| `tools/` | `sanitizer_exercise.py`, run by `scripts/run_sanitizer.sh` under compute-sanitizer |

A test that imports vLLM or builds a CUDA extension at module scope must be a `test_plugin_*.py` file or live under
`tests/live/` or `tests/tools/`, so the `cpu` tier never collects it.
