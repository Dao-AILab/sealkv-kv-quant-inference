#!/usr/bin/env python3
"""SWE-bench Verified table across every arm, plus paired exact McNemar.

Each arm contributes a set of resolved instance ids and a set of DECIDED ids
(submitted minus error). An instance whose container failed to build is not
evidence either way, so each pairwise test runs over the INTERSECTION of the two
arms' decided sets -- which is why n differs slightly per row.

Two input modes:
  --verdicts FILE   JSON with, per arm, submitted / resolved / unresolved / empty /
                    error instance-id lists (a disjoint partition of submitted).
  --report ARM=PATH[,PATH...]   one or more raw harness report json files (each
                    with submitted_ids / resolved_ids / unresolved_ids /
                    empty_patch_ids / error_ids) for a given arm, repeatable.
                    Several reports for one arm are merged: for each instance
                    id, the outcome is taken from the LAST report (in the order
                    given) whose own submitted_ids include that id, so a re-score
                    overrides only the ids it re-decided.

At least one arm must be `bf16` for the McNemar section to run; every other arm
is compared against it.
"""
from __future__ import annotations
import argparse
import json

from math import comb

BYTES_PER_TOK_HEAD = {"bf16": 512, "k4v4": 141, "k4v2": 109, "k2v2": 77}
DISPLAY_NAME = {"bf16": "BF16", "k4v4": "SealKV K4V4", "k4v2": "SealKV K4V2", "k2v2": "SealKV K2V2"}
N_TOTAL = 500


def _outcome_map(report: dict) -> tuple[set, dict]:
    m: dict[str, str] = {}
    for i in report["resolved_ids"]:
        m[i] = "resolved"
    for i in report.get("empty_patch_ids", []):
        m[i] = "empty"
    for i in report.get("unresolved_ids", []):
        m.setdefault(i, "unresolved")
    for i in report.get("error_ids", []):
        m[i] = "error"
    sub = set(report["submitted_ids"])
    missing = sub - set(m)
    assert not missing, f"{len(missing)} submitted id(s) have no outcome: {sorted(missing)[:5]}"
    return sub, m


def load_reports(paths: list[str]) -> dict:
    """Merge several raw harness report json files for one arm (see module docstring)."""
    m: dict[str, str] = {}
    for p in paths:
        _, pm = _outcome_map(json.load(open(p)))
        m.update(pm)
    buckets = {"resolved": set(), "unresolved": set(), "empty": set(), "error": set()}
    for i, o in m.items():
        buckets[o].add(i)
    return {"submitted": set(m), "resolved": buckets["resolved"],
            "unresolved": buckets["unresolved"], "empty": buckets["empty"],
            "error": buckets["error"]}


def load_verdict_entry(v: dict) -> dict:
    return {"submitted": set(v["submitted"]), "resolved": set(v["resolved"]),
            "unresolved": set(v["unresolved"]), "empty": set(v["empty"]),
            "error": set(v["error"])}


def decided(a: dict) -> set:
    return a["resolved"] | a["unresolved"] | a["empty"]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial on the discordant pairs (b + c trials, p = 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def build_table(arms: dict) -> str:
    L = [f"# SWE-bench Verified -- Qwen3-Coder-30B-A3B-Instruct, {N_TOTAL} instances", ""]
    L.append("| arm | B/tok/head | resolved / %d | rate | empty patch | undecided |" % N_TOTAL)
    L.append("|---|---|---|---|---|---|")
    for name, a in sorted(arms.items(), key=lambda kv: -len(kv[1]["resolved"])):
        b = BYTES_PER_TOK_HEAD.get(name)
        L.append("| %s | %s | %d | %.1f%% | %d | %d |" % (
            DISPLAY_NAME.get(name, name), b or "--", len(a["resolved"]),
            100 * len(a["resolved"]) / N_TOTAL, len(a["empty"]), len(a["error"])))

    if "bf16" not in arms:
        L.append("\n(no bf16 arm supplied: skipping the paired McNemar section)")
        return "\n".join(L) + "\n"

    L += ["", "## Paired exact McNemar against BF16 (instances decided in both arms)", "",
          "| arm | n | BF16-only | arm-only | both | neither | exact p |", "|---|---|---|---|---|---|---|"]
    bf = arms["bf16"]
    for name, a in sorted(arms.items()):
        if name == "bf16":
            continue
        dec = decided(bf) & decided(a)
        rb, ra = bf["resolved"] & dec, a["resolved"] & dec
        only_bf, only_a = len(rb - ra), len(ra - rb)
        p = mcnemar_exact(only_bf, only_a)
        mark = f"**{p:.3f}**" if p < 0.05 else f"{p:.3f}"
        L.append("| %s | %d | %d | %d | %d | %d | %s |" % (
            DISPLAY_NAME.get(name, name), len(dec), only_bf, only_a,
            len(rb & ra), len(dec) - len(rb | ra), mark))
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verdicts", help="JSON file of per-arm instance-id lists (see the module docstring)")
    ap.add_argument("--report", action="append", default=[],
                    help="ARM=PATH[,PATH...] -- one or more raw harness report json files for ARM; repeatable")
    ap.add_argument("--markdown", action="store_true", help="no-op; the table is always Markdown")
    args = ap.parse_args()

    arms: dict = {}
    if args.verdicts:
        v = json.load(open(args.verdicts))
        for arm, entry in v.items():
            arms[arm] = load_verdict_entry(entry)
    for spec in args.report:
        arm, _, paths = spec.partition("=")
        if not arm or not paths:
            raise SystemExit(f"--report expects ARM=PATH[,PATH...], got {spec!r}")
        arms[arm] = load_reports(paths.split(","))
    if not arms:
        raise SystemExit("give --verdicts FILE and/or one or more --report ARM=PATH")

    for name, a in arms.items():
        parts = a["resolved"] | a["unresolved"] | a["empty"] | a["error"]
        assert parts == a["submitted"], f"{name}: resolved/unresolved/empty/error do not partition submitted"

    print(build_table(arms), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
