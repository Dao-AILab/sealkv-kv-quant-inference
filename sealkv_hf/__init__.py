"""SealKV simulated quantizer (``sealkv_hf``): a PyTorch fake-quant reference.

It patches the attention path of a Hugging Face ``transformers`` model, or of vLLM 0.16, so
that completed 16-token blocks of rotated K and V are replaced by their trellis
reconstruction. A BF16 sink and recent window are kept. Use it to test algorithm changes or
bit-width combinations that the fast kernels do not support. For served throughput use the
``sealkv_vllm`` plugin. See ``sealkv_hf/README.md`` for how the simulated quantizer differs from it.

Importing this package does not touch CUDA or import vLLM or ``transformers``.
"""

from .quantizer import FP16Identity, KVQuantizer, SimConfig, TrellisQuantizer, get_rotation
from .spec import SimSpec, arm_spec, build_kv_quantizer_pair, legacy_to_sim_spec, parse

__all__ = [
    "FP16Identity", "KVQuantizer", "SimConfig", "TrellisQuantizer", "get_rotation",
    "SimSpec", "arm_spec", "build_kv_quantizer_pair", "legacy_to_sim_spec", "parse",
]
