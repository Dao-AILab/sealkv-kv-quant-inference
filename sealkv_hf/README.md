# sealkv_hf: simulated SealKV quantizer

A pure-PyTorch, fake-quant version of SealKV that hooks into an unmodified Hugging Face `transformers` model or
vLLM engine: completed 16-token blocks are rotated, mean-subtracted, trellis-coded and immediately reconstructed in
place, and attention then runs on the reconstructed BF16 values.

It is meant for developers who do not want to touch the CUDA kernels:

- quickly testing an algorithmic change or a rewrite of the math (a new codebook, a different scaling rule, a
  different block-mean format) before porting it to the kernels;
- simulating bit-width combinations the fast kernels do not support (K3V3, K6V6, asymmetric K/V such as K3V2,
  other sink/window/block sizes, head dimension 64).

It gives no speedup and no memory saving; use `sealkv_vllm` for serving. Unlike the served codec, which stores the
block mean in INT4, the simulated quantizer keeps the block mean in FP32 by default (`mean=fp32`).

## Use

vLLM (eager mode, one page = one seal block):

```python
from sealkv_hf import vllm_stream
vllm_stream.install("sealkv:k3v3", head_dim=128, max_model_len=4096)    # before building the engine
from vllm import LLM
llm = LLM(model="Qwen/Qwen3-8B", enforce_eager=True, block_size=16,
          enable_prefix_caching=False, enable_chunked_prefill=False)
vllm_stream.assert_engine_safe(llm, 16)                                 # fails if the settings were ignored
...
print(vllm_stream.block_streaming_stats())
```

Hugging Face:

```python
from sealkv_hf import hf_stream
with hf_stream.install("sealkv:k4v2", model, head_dim=128):
    output = model.generate(...)
print(hf_stream.stats())
```

For GPT-OSS use `sealkv_hf.gptoss_hook.install_sealkv_gptoss` (vLLM) or `sealkv_hf.hf_gptoss.install` (Hugging
Face) with `T=64`; sliding-window layers are left in BF16.

Check the counters after a run (`done_keys` / `blocks_sealed`, `rot_fired` / `rope_calls`): they must be non-zero
once a sequence is longer than the sink plus window (384 tokens by default). A zero means the hook did not run
and the model ran plain BF16.

## Spec strings

```
sealkv:k{K}v{V}[,T={T}][,L={L}][,sink={P}][,window={W}][,block={B}][,mean=FMT][,rot=MODE]
```

Defaults: `T=128, L=10, sink=128, window=256, block=16, mean=fp32, rot=rht`. `K` and `V` may differ. `mean` is the
format the block mean is stored in before it is subtracted (`fp32`, `int4`, `nvfp4`, `nvfp8`, `bf16`); `rot=none`
turns the Hadamard rotation off. `spec.arm_spec("k3v3")` returns the default spec for a short name (`k2v2`,
`k3v3`, `k4v2`, `k4v4`).

K = 2 and K = 4 at T = 128 use the CUDA encoders from `sealkv.kernels.encoders` (an H100 is needed). Other widths
and T = 64 use the PyTorch Viterbi search in `sealkv.trellis_ref`, which also runs on a CPU, slowly.
`SEALKV_TRELLIS_BACKEND` overrides the choice and `sealkv.trellis.backend_report()` shows which backend ran.

## Files

| File | Contents |
|---|---|
| `spec.py` | Spec parser and `build_kv_quantizer_pair` (a K and a V quantizer sharing one rotation) |
| `quantizer.py` | `TrellisQuantizer`, `get_rotation`, `dequantize` |
| `block_codec.py` | Block-level encode/decode: subtract the (optionally quantized) block mean, scale, trellis-code |
| `ablation_codecs.py` | INT round-to-nearest codec, per-role widths, bits/value accounting |
| `hf_stream.py`, `hf_gptoss.py` | Hugging Face hooks |
| `vllm_stream.py`, `gptoss_hook.py` | vLLM 0.16 hooks (attention forwards derived from vLLM, Apache-2.0) |

Requirements: `torch`; `transformers` for the Hugging Face hooks; vLLM 0.16 for the vLLM hooks.
