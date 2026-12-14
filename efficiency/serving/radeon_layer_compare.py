"""Locate the first mismatching Qwen3 attention layer and token on the WikiText serving prefix."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wikitext", required=True)
    parser.add_argument("--arm", choices=["k4v4", "k4v2", "k2v2"], required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-reference", action="store_true")
    args = parser.parse_args()
    os.environ.update(SEALKV_KBITS=args.arm[1], SEALKV_VBITS=args.arm[3], SEALKV_POOL_BYTES_PER_TOK="1",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0")
    import torch
    import sealkv_vllm
    from benchmarks.kld import harness
    from benchmarks.kld.served_kld import _Hook, _install_hook
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.qwen3 import Qwen3Attention
    from sealkv.kernels.native_hip import backend

    sealkv_vllm.install()
    _install_hook()
    model = LLM(model=args.model, dtype="bfloat16", max_model_len=4160, max_num_seqs=2,
                gpu_memory_utilization=.65, enforce_eager=True, enable_prefix_caching=False,
                enable_chunked_prefill=False, max_num_batched_tokens=4224, attention_backend="CUSTOM",
                kv_cache_dtype="sealkv", num_gpu_blocks_override=2*math.ceil(4160/16)+256)
    chunks = harness.load_wikitext2_tokens(model.get_tokenizer(), args.wikitext, harness.N_CTX, 2)
    prefix, steps = 2048, 3
    _Hook.n, _Hook.step, _Hook.rec_start = 2, 0, 0
    _Hook.targets = torch.stack([c[prefix:prefix+steps] for c in chunks]).cuda()
    _Hook.rec = torch.empty((2, steps, model.llm_engine.model_config.get_vocab_size()), device="cuda")
    orig = Qwen3Attention.forward
    fingerprints = []
    decode_rows = []
    def capture(layer, *inputs, **kwargs):
        result = orig(layer, *inputs, **kwargs)
        rows = result.detach().contiguous().cpu().view(torch.uint8)
        # Per-row fingerprints let us compare every prefill token in every layer.
        fingerprints.append([hashlib.sha256(row.numpy()).hexdigest() for row in rows])
        if _Hook.step:
            decode_rows.append(result.detach().cpu())
        return result
    _Hook.armed = True
    try:
        with patch.object(Qwen3Attention, "forward", capture):
            out = model.generate([{"prompt_token_ids": c[:prefix].tolist()} for c in chunks],
                                 SamplingParams(temperature=0, max_tokens=steps, ignore_eos=True), use_tqdm=False)
    finally:
        _Hook.armed = False
    assert [list(x.outputs[0].token_ids) for x in out] == _Hook.targets.tolist()
    layers = model.llm_engine.model_config.hf_config.num_hidden_layers
    assert len(fingerprints) == steps * layers and len(decode_rows) == (steps - 1)*layers
    result = dict(arm=args.arm, model=args.model, backend=backend(), layers=layers, prefix=prefix, steps=steps)
    identity = [hashlib.sha256(c.numpy().tobytes()).hexdigest() for c in chunks]
    if args.save_reference:
        torch.save(dict(identity=identity, digests=fingerprints, decode=decode_rows, logits=_Hook.rec.cpu()), args.reference)
    else:
        ref = torch.load(args.reference, weights_only=True)
        assert ref["identity"] == identity
        first = None
        different = []
        for idx, (a, b) in enumerate(zip(ref["digests"], fingerprints)):
            assert len(a) == len(b) == (prefix*2 if idx < layers else 2)
            changed = [j for j, (x,y) in enumerate(zip(a,b)) if x != y]
            different.append(len(changed))
            if changed and first is None:
                step, layer = divmod(idx, layers)
                row = changed[0]
                first = dict(decode_step=step, layer=layer, sequence=row if step else row//prefix,
                             token_position=prefix - 1 + step if step else row%prefix)
                if step:
                    old, new = ref["decode"][idx-layers][row].float(), decode_rows[idx-layers][row].float()
                    first.update(rel_l2=((old-new).norm()/old.norm()).item(), max_abs=(old-new).abs().max().item())
        result.update(first_difference=first, changed_rows_per_call=different,
                      max_abs_logp_by_step=(_Hook.rec.cpu()-ref["logits"]).abs().amax(dim=(0,2)).tolist())
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
