"""Account for the fixed-size SealKV stores in one snapshot of a serving batch.

Run from the repository root with python -m efficiency.serving.slot_capacity.
Only the KV tensors counted by per_slot_bytes are included. No model or GPU is needed.
"""
import argparse
import json

from sealkv.bits import SLOT_B, per_slot_bytes


def slot_capacity(lengths, max_model_len, max_num_seqs, kbits, vbits, n_layers=36, n_kv_heads=8):
    """Split reserved KV bytes into active, unused, idle and CUDA graph padding capacity.

    For an active request, compare its full slot to the same layout sized for its
    current context. This keeps the BF16 regions, block rounding and guard rows
    in both terms; it does not assume that a paged implementation can reclaim them.
    """
    if min(max_model_len, max_num_seqs, n_layers, n_kv_heads) <= 0:
        raise ValueError("model length, slot count, layers and KV heads must be positive")
    if len(lengths) > max_num_seqs:
        raise ValueError("more active requests than max_num_seqs")
    if any(length < 1 or length > max_model_len for length in lengths):
        raise ValueError("each active context length must be in [1, max_model_len]")
    if (kbits, vbits) not in SLOT_B:
        raise ValueError("unsupported serving width")

    def slot(length):
        return per_slot_bytes(length, kbits, vbits, n_layers, n_kv_heads)

    full = slot(max_model_len)
    active = sum(slot(length) for length in lengths)
    return {
        "reserved_bytes": (max_num_seqs + 1) * full,
        "right_sized_bytes": active,
        "active_slack_bytes": len(lengths) * full - active,
        "idle_bytes": (max_num_seqs - len(lengths)) * full,
        "dummy_bytes": full,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", required=True,
                        help="current context tokens per active request, including generated tokens")
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-num-seqs", type=int, required=True)
    parser.add_argument("--layers", type=int, default=36, help="default: 36 (Qwen3-8B)")
    parser.add_argument("--kv-heads", type=int, default=8, help="default: 8 (Qwen3-8B)")
    args = parser.parse_args()
    try:
        reports = {
            f"k{k}v{v}": slot_capacity(args.lengths, args.max_model_len, args.max_num_seqs,
                                       k, v, args.layers, args.kv_heads)
            for k, v in SLOT_B
        }
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
