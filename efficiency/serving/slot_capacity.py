"""Compare SealKV slot reservation with per-step demand from a batch or a trace.

Run from the repository root with python -m efficiency.serving.slot_capacity.
Only the KV tensors counted by per_slot_bytes are included. No model or GPU is needed.
"""
import argparse
import json

from sealkv import frame
from sealkv.bits import BF16_BYTES, SLOT_B, per_slot_bytes


def _check_lengths(lengths, max_model_len, max_num_seqs):
    if len(lengths) > max_num_seqs:
        raise ValueError("more active requests than max_num_seqs")
    if any(type(length) is not int or not 1 <= length <= max_model_len for length in lengths):
        raise ValueError("each active context length must be in [1, max_model_len]")


def slot_capacity(lengths, max_model_len, max_num_seqs, kbits, vbits, n_layers=36, n_kv_heads=8):
    """Split reserved KV bytes into active, unused, idle and CUDA graph padding capacity.

    For an active request, compare its full slot to the same layout sized for its
    current context. This keeps the BF16 regions, block rounding and guard rows
    in both terms.
    """
    if min(max_model_len, max_num_seqs, n_layers, n_kv_heads) <= 0:
        raise ValueError("model length, slot count, layers and KV heads must be positive")
    _check_lengths(lengths, max_model_len, max_num_seqs)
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


def middle_pages(length, page_tokens):
    # A decode writes row L-354, ahead of the last row read by attention.
    # Pages aligned to a stage also cover prefill's last whole 16-token block.
    # Keep one writable page for early decode steps that target the trash row.
    written = frame.middle_row(length) + 1
    return max(1, (written + page_tokens - 1) // page_tokens)


def _context_cap(limit, slot_budget, k, v, layers, heads):
    """Largest allowed context at this concurrency, including alignment costs."""
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if per_slot_bytes(mid, k, v, layers, heads) <= slot_budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def replay(lines, max_model_len, max_num_seqs, n_layers=36, n_kv_heads=8, page_tokens=32, budget_mib=None):
    """Stream JSONL snapshots once. Model paging only the quantized middle."""
    if page_tokens <= 0 or page_tokens % frame.STAGE:
        raise ValueError(f"page size must be a positive multiple of {frame.STAGE}")
    if budget_mib is not None and budget_mib <= 0:
        raise ValueError("KV budget must be positive")
    # All serving widths use the same page geometry. Count pages once per step.
    steps = peak_pages = total_pages = max_active = longest = 0
    for line_no, line in enumerate(lines, 1):
        try:
            lengths = json.loads(line)
            if not isinstance(lengths, list):
                raise ValueError("expected a JSON array of context lengths")
            _check_lengths(lengths, max_model_len, max_num_seqs)
        except ValueError as exc:
            raise ValueError(f"trace line {line_no}: {exc}") from exc
        pages = sum(middle_pages(n, page_tokens) for n in lengths)
        steps += 1
        total_pages += pages
        peak_pages = max(peak_pages, pages)
        max_active = max(max_active, len(lengths))
        longest = max(longest, max(lengths, default=0))
    if not steps:
        raise ValueError("empty trace")

    widths = {}
    for (k, v), row_bytes in SLOT_B.items():
        slots = slot_capacity([], max_model_len, max_num_seqs, k, v, n_layers, n_kv_heads)
        # Every slot keeps a BF16 sink and ring. Keep the dummy slot at full size.
        dense = n_layers * n_kv_heads * (frame.P + frame.W) * BF16_BYTES
        fixed = slots["dummy_bytes"] + max_num_seqs * dense
        page = page_tokens * row_bytes * n_layers * n_kv_heads
        report = {
            "reserved_bytes": slots["reserved_bytes"],
            "paged_peak_bytes": fixed + peak_pages * page,
            "paged_mean_bytes": fixed + total_pages * page / steps,
        }
        if budget_mib is not None:
            budget = budget_mib * 2**20
            report["max_fixed_seqs_in_budget"] = max(0, budget // slots["dummy_bytes"] - 1)
            report["fixed_context_cap"] = _context_cap(
                max_model_len, budget // (max_num_seqs + 1), k, v, n_layers, n_kv_heads)
            report["paged_peak_fits_budget"] = report["paged_peak_bytes"] <= budget
        widths[f"k{k}v{v}"] = report
    return {"steps": steps, "max_active": max_active, "max_observed_length": longest, "page_tokens": page_tokens,
            "peak_middle_pages": peak_pages, "widths": widths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lengths", type=int, nargs="+",
                        help="current context tokens per active request, including generated tokens")
    source.add_argument("--trace", help="replay one JSON array of lengths per scheduler step")
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-num-seqs", type=int, required=True)
    parser.add_argument("--layers", type=int, default=36, help="default: 36 (Qwen3-8B)")
    parser.add_argument("--kv-heads", type=int, default=8, help="default: 8 (Qwen3-8B)")
    parser.add_argument("--page-tokens", type=int, help="middle page size for replay (default: 32)")
    parser.add_argument("--budget-mib", type=int, help="KV tensors only, for replay")
    args = parser.parse_args()
    try:
        if args.trace is not None:
            with open(args.trace, encoding="utf-8") as lines:
                reports = replay(lines, args.max_model_len, args.max_num_seqs, args.layers,
                                 args.kv_heads, frame.STAGE if args.page_tokens is None else args.page_tokens,
                                 args.budget_mib)
        else:
            if args.page_tokens is not None or args.budget_mib is not None:
                parser.error("--page-tokens and --budget-mib require --trace")
            reports = {
                f"k{k}v{v}": slot_capacity(args.lengths, args.max_model_len, args.max_num_seqs,
                                           k, v, args.layers, args.kv_heads)
                for k, v in SLOT_B
            }
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
