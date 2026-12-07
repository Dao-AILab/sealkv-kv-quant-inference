#!/usr/bin/env python3
"""Fill idle GPUs with workers for whatever is still pending, until nothing is.

Why this exists: a fixed shard dealt to each GPU at launch cannot absorb a GPU that frees
up later (one card finishes while another still has hours to go), and it cannot restart cleanly
after a box termination without re-planning by hand. This loop does both:

  every INTERVAL seconds, for every GPU in --gpus:
    if no worker of ours is alive on it and its memory is idle,
    and some arm still has pending work (no prediction.json, not claimed by a live
    worker), launch ONE worker on it with the arm's WHOLE pending list.

Workers given the same list do not collide: gpu_worker.py claims each instance with an O_EXCL
file on EFS before running it, so N workers on one list act as a work queue.

Ordering per launch (so late joiners never duplicate what a pre-claim, statically
sharded worker is about to do): instances that no live static shard still owns come
first; the remainder is walked in REVERSE, i.e. from the tails of the static shards.
A static worker reaching an index that a joiner already finished simply skips it.

Arm choice when a GPU frees: round-robin over the arms that still have more pending
instances than running workers, so the slowest arm's tail gets help right away.

Exit: when every arm in --arms has no pending work and no live worker.

Usage:
  autoscale.py                       # GPUs from --gpus, arms from --arms, loop
  autoscale.py --reset-claims        # on a NEW box: drop claims of workers that died
  autoscale.py --dry-run             # print what would be launched, launch nothing
  autoscale.py --once                # one pass, then exit

gpu_worker.py, plan_shards.py and launch.sh run a fixed static shard. autoscale.py is for runs
across more GPUs than a fixed shard covers. launch.sh is the default entry point.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arms as A  # noqa: E402

_spec = importlib.util.spec_from_file_location("gw", os.path.join(HERE, "gpu_worker.py"))
gw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gw)                      # claim_state / _pid_alive / HOST

ROOT = A.ROOT
LOGD = os.environ.get("LOGD", f"{ROOT}/logs")
SHARDD = f"{LOGD}/shards"
BASE_PORT = int(os.environ.get("BASE_PORT", "8200"))
PY = os.environ.get("SWEBV_DRIVER_PY", sys.executable)


def say(msg: str) -> None:
    print(f"[autoscale {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ universes
def universe(arm: str, start: int, end: int) -> list[int]:
    """The instance set an arm is responsible for."""
    p = f"{ROOT}/only_{arm}.json"
    if os.path.exists(p):
        o = json.load(open(p))
        idx = o[arm] if isinstance(o, dict) else o
        return sorted(int(i) for i in idx)
    return list(range(start, end))


def has_pred(arm: str, i: int) -> bool:
    return os.path.exists(f"{A.ARMS[arm]['outdir']}/{i}/prediction.json")


def pending(arm: str, uni: list[int]) -> tuple[list[int], list[int]]:
    """(claimable pending, pending but in flight on a live worker)."""
    free, busy = [], []
    for i in uni:
        if has_pred(arm, i):
            continue
        (busy if gw.claim_state(arm, i) == "other" else free).append(i)
    return free, busy


# ------------------------------------------------------------------ workers
def worker_pid(g: int):
    try:
        pid = int(open(f"{LOGD}/worker_gpu{g}.pid").read().strip())
    except Exception:
        return None
    return pid if gw._pid_alive(pid) else None


def gpu_mem_mib(g: int) -> int:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                        "-i", str(g)], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split()[0])
    except Exception:
        return 10 ** 9                       # unreadable -> treat as busy


def shard_of(g: int) -> dict | None:
    try:
        return json.load(open(f"{SHARDD}/shard_gpu{g}.json"))
    except Exception:
        return None


def live_static_remaining(arm: str, gpus: list[int]) -> set[int]:
    """Indices a LIVE, statically-sharded (pre-claim) worker still intends to run."""
    out: set[int] = set()
    for g in gpus:
        if worker_pid(g) is None:
            continue
        sh = shard_of(g)
        if not sh or sh.get("dynamic"):
            continue
        out.update(i for i in sh.get("work", {}).get(arm, []) if not has_pred(arm, i))
    return out


def running_workers(arm: str, gpus: list[int]) -> int:
    n = 0
    for g in gpus:
        if worker_pid(g) is None:
            continue
        sh = shard_of(g)
        if sh and arm in sh.get("work", {}) and sh["work"][arm]:
            n += 1
    return n


def launch(arm: str, g: int, order: list[int], dry: bool) -> None:
    os.makedirs(SHARDD, exist_ok=True)
    port = BASE_PORT + g
    shard = {"gpu": g, "arms": [arm], "work": {arm: order}, "dynamic": True,
             "launched_by": "autoscale", "t": time.strftime("%F %T")}
    sp = f"{SHARDD}/shard_gpu{g}.json"
    cmd = [PY, os.path.join(HERE, "gpu_worker.py"), "--gpu", str(g), "--port", str(port),
           "--shard", sp, "--arms", arm]
    say(f"launch gpu{g} <- {arm}: {len(order)} candidates, first {order[:4]}..., port {port}"
        + ("  [DRY RUN]" if dry else ""))
    if dry:
        return
    tmp = sp + ".tmp"
    json.dump(shard, open(tmp, "w"), indent=1)
    os.replace(tmp, sp)
    wl = open(f"{LOGD}/worker_gpu{g}.log", "a")
    p = subprocess.Popen(cmd, stdout=wl, stderr=subprocess.STDOUT, start_new_session=True,
                         stdin=subprocess.DEVNULL)
    with open(f"{LOGD}/worker_gpu{g}.pid", "w") as f:
        f.write(str(p.pid))


def reset_claims(arms: list[str], gpus: list[int]) -> None:
    alive = [g for g in gpus if worker_pid(g) is not None]
    if alive:
        raise SystemExit(f"--reset-claims refused: workers alive on gpus {alive}")
    n = 0
    for arm in arms:
        for c in glob.glob(f"{A.ARMS[arm]['outdir']}/*/.claim"):
            if not os.path.exists(os.path.join(os.path.dirname(c), "prediction.json")):
                os.unlink(c)
                n += 1
    say(f"reset {n} stale claim(s) (instances without a prediction)")


# ------------------------------------------------------------------ main loop
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--arms", default="bf16,k4v4,k4v2,k2v2")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=500)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--idle-mib", type=int, default=2000)
    ap.add_argument("--reset-claims", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    gpus = [int(x) for x in a.gpus.split(",") if x != ""]
    arm_list = [x for x in a.arms.split(",") if x]
    if a.reset_claims:
        reset_claims(arm_list, gpus)
    unis = {arm: universe(arm, a.start, a.end) for arm in arm_list}
    say(f"gpus {gpus}; arms {arm_list}; universes " +
        ", ".join(f"{arm}={len(u)}" for arm, u in unis.items()))

    rr = 0
    while True:
        # ---- state
        state = {}
        for arm in arm_list:
            free, busy = pending(arm, unis[arm])
            state[arm] = (free, busy, running_workers(arm, gpus))
        summary = "  ".join(f"{arm}: pending {len(f)} (+{len(b)} in flight), workers {w}"
                            for arm, (f, b, w) in state.items())
        idle = [g for g in gpus if worker_pid(g) is None and gpu_mem_mib(g) < a.idle_mib]
        say(f"{summary}  | idle gpus {idle}")

        # ---- done?
        if all(not f and not b and w == 0 for f, b, w in state.values()):
            say("all arms complete and no workers alive -- exiting")
            return 0

        # ---- fill idle GPUs, round-robin over arms that can use another worker
        for g in idle:
            cands = [arm for arm in arm_list if len(state[arm][0]) > state[arm][2]]
            if not cands:
                break
            arm = cands[rr % len(cands)]
            rr += 1
            free = state[arm][0]
            static_rem = live_static_remaining(arm, gpus) & set(free)
            order = sorted(set(free) - static_rem) + sorted(static_rem, reverse=True)
            launch(arm, g, order, a.dry_run)
            # count it so the next idle GPU in this same pass sees the new worker
            f, b, w = state[arm]
            state[arm] = (f, b, w + 1)
            time.sleep(0 if a.dry_run else 3)      # stagger weight loads

        if a.once or a.dry_run:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
