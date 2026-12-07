#!/usr/bin/env python3
"""One GPU's share of the SWE-bench-Verified instances, all four arms (bf16, k4v4,
k4v2, k2v2).

The worker owns ONE GPU and walks the arms in order. For each arm it brings up
that arm's vLLM server on its own port, runs its own instances sequentially
against it, tears the server down, and moves to the next arm. It never
synchronises with the other workers: a GPU that finishes bf16 early starts k4v4
immediately.

Resumability: an existing prediction.json is skipped, so a killed worker can be
relaunched with the same shard. A per-(arm, gpu) progress file lets a long run be
watched without parsing logs (see status.sh).

This process itself must have `agentstop` and `mini-swe-agent` importable (it
imports `minisweagent.environments.docker` directly, below) -- run it with the
venv `setup_agent_env.sh` builds, or point SWEBV_AGENTSTOP_SRC at that repo's
`src/` if you keep it un-installed.

Usage:
  gpu_worker.py --gpu 1 --port 8201 --indices 150,157,164,...  [--arms bf16,k4v4,...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms as A  # noqa: E402

# Only needed if `agentstop` is not already pip-installed (editable or not) into
# the interpreter running THIS file; setup_agent_env.sh's venv needs neither.
AGENTSTOP_SRC = os.environ.get("SWEBV_AGENTSTOP_SRC")

ARGS = None

# Docker Hub rate-limits anonymous pulls (about 100 per 6 h per IP), and a run can need up to 500
# distinct SWE-bench images, so `docker run` can return HTTP 429 for a while. Each arm retries its
# gaps with the server still up. `docker login` (see README) avoids the need for retries.
RETRY_ROUNDS = int(os.environ.get("SWEBV_RETRY_ROUNDS", "6"))
RETRY_WAIT_S = int(os.environ.get("SWEBV_RETRY_WAIT_S", "2700"))

# ---------------------------------------------------------------- work claims
# Workers may receive the same pending list (the autoscaler does this so a GPU that frees up late can
# join an arm in progress). Per-instance claim files `<outdir>/<idx>/.claim` (created with O_CREAT|O_EXCL,
# holding "host pid epoch") stop two live workers from running one instance. A claim is stale, and can be
# taken over, when its pid is dead on this host or it is older than CLAIM_TTL_S. prediction.json is the
# source of truth for "done".
import socket
HOST = socket.gethostname()
CLAIM_TTL_S = int(os.environ.get("SWEBV_CLAIM_TTL_S", str(A.AGENT_TIMEOUT_S + 3600)))
POLL_OTHERS_S = int(os.environ.get("SWEBV_POLL_OTHERS_S", "180"))


def _claim_path(arm: str, idx: int) -> str:
    return f"{A.ARMS[arm]['outdir']}/{idx}/.claim"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim_state(arm: str, idx: int) -> str:
    """'free' | 'mine' | 'other' (live claim by someone else) | 'stale'."""
    try:
        host, pid, t = open(_claim_path(arm, idx)).read().split()
        pid, t = int(pid), float(t)
    except FileNotFoundError:
        return "free"
    except Exception:
        return "stale"                       # partial / unreadable file
    if host == HOST and pid == os.getpid():
        return "mine"
    if time.time() - t > CLAIM_TTL_S:
        return "stale"
    if host == HOST and not _pid_alive(pid):
        return "stale"
    return "other"


def try_claim(arm: str, idx: int) -> bool:
    d = f"{A.ARMS[arm]['outdir']}/{idx}"
    os.makedirs(d, exist_ok=True)
    p = _claim_path(arm, idx)
    st = claim_state(arm, idx)
    if st == "mine":
        return True
    if st == "other":
        return False
    if st == "stale":
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return claim_state(arm, idx) == "mine"
    with os.fdopen(fd, "w") as f:
        f.write(f"{HOST} {os.getpid()} {time.time():.0f}\n")
    return True


def _has_pred(arm: str, idx: int) -> bool:
    return os.path.exists(f"{A.ARMS[arm]['outdir']}/{idx}/prediction.json")


def log(msg: str) -> None:
    print(f"[gpu{ARGS.gpu} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------- server
def wait_health(port: int, proc, tries: int = 480, interval: int = 5) -> bool:
    """480*5 = 40 min: the quantized arms install a python patch and (for k4v4)
    build the trellis tables at startup, which is minutes slower than BF16."""
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(tries):
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(interval)
    return False


def launch_server(arm: str):
    a = A.ARMS[arm]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(ARGS.gpu)
    env["HF_HOME"] = A.HF_HOME
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    env["TRITON_CACHE_DIR"] = f"{A.ROOT}/.triton_{a['triton_tag']}/gpu{ARGS.gpu}"
    # arm-specific environment: SEALKV_KBITS/SEALKV_VBITS select the codec width
    # inside the `sealkv_vllm` plugin (empty for bf16)
    for k, v in A.server_env(arm).items():
        env[k] = v
    os.makedirs(env["TRITON_CACHE_DIR"], exist_ok=True)
    os.makedirs(a["outdir"], exist_ok=True)

    cmd = A.server_cmd(arm, ARGS.port, legacy_mode=ARGS.legacy_mode)
    srv_log = f"{a['outdir']}/gpu{ARGS.gpu}.vllm.log"
    log(f"[{arm}] launching vLLM: kv={a.get('kv')} port={ARGS.port} -> {srv_log}")
    lf = open(srv_log, "a")
    lf.write(f"\n==== {time.strftime('%F %T')} gpu{ARGS.gpu} {arm}: "
             f"{' '.join(cmd)}\n")
    lf.flush()
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    if not wait_health(ARGS.port, proc):
        log(f"[{arm}] SERVER FAILED (see {srv_log})")
        try:
            os.killpg(os.getpgid(proc.pid), 15)
        except Exception:
            proc.terminate()
        lf.close()
        return None, None
    log(f"[{arm}] server healthy")
    return proc, lf


def kill_server(proc, lf, arm: str) -> None:
    log(f"[{arm}] tearing down server")
    try:
        os.killpg(os.getpgid(proc.pid), 15)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    for _ in range(60):
        if proc.poll() is not None:
            break
        time.sleep(1)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), 9)
        except Exception:
            pass
    try:
        lf.close()
    except Exception:
        pass
    # the next arm needs the whole card; give the driver a moment to reap it
    time.sleep(10)


# --------------------------------------------------------------------- task
def run_task(arm: str, idx: int, manifest) -> str:
    a = A.ARMS[arm]
    m = next(x for x in manifest if x["idx"] == idx)
    instance_id, image = m["instance_id"], m["image"]
    tdir = f"{a['outdir']}/{idx}"
    os.makedirs(tdir, exist_ok=True)
    prompt_path = f"{A.PROMPT_BASE}/{idx}/prompt.txt"
    trace_path = f"{tdir}/trace.json"
    pred_path = f"{tdir}/prediction.json"
    if os.path.exists(pred_path):
        log(f"[{arm}] idx={idx} already done, skip")
        return "skip"
    if not os.path.exists(prompt_path):
        log(f"[{arm}] idx={idx} NO PROMPT at {prompt_path}; run prep_manifest.py")
        return "noprompt"

    log(f"[{arm}] idx={idx} {instance_id}: container from {image[-58:]}")
    if AGENTSTOP_SRC and AGENTSTOP_SRC not in sys.path:
        sys.path.insert(0, AGENTSTOP_SRC)
    from minisweagent.environments.docker import DockerEnvironment

    docker_env = None
    for attempt in range(4):
        try:
            docker_env = DockerEnvironment(image=image, cwd="/testbed",
                                           pull_timeout=A.DOCKER_PULL_TIMEOUT_S)
            break
        except Exception as e:
            wait = 30 * (attempt + 1)
            log(f"[{arm}] idx={idx} docker attempt {attempt+1} failed: {e}; wait {wait}s")
            subprocess.run(["docker", "container", "prune", "-f"], capture_output=True)
            time.sleep(wait)
    if docker_env is None:
        log(f"[{arm}] idx={idx} docker FAIL after retries; skipping")
        return "dockerfail"
    cid = docker_env.container_id
    log(f"[{arm}] idx={idx} container {cid[:12]}, running agent")

    aenv = dict(os.environ)
    aenv["OPENAI_API_KEY"] = "dummy"
    aenv["HF_HOME"] = A.HF_HOME
    acmd = [A.AGSTOP_PY, "-m", "agentstop.agents.run",
            "--agent_type", "swebench_logprobs",
            "--docker_id", cid,
            "--model_id", f"openai/{a['served']}",
            "--model_type", "litellm",
            "--api_base", f"http://127.0.0.1:{ARGS.port}/v1",
            "--prompt_path", prompt_path] + A.AGENT_ARGS + [
            "--trace_path", trace_path]
    t0 = time.time()
    rc = -1
    try:
        with open(f"{tdir}/run.log", "w") as rf:
            rc = subprocess.call(acmd, env=aenv, cwd=(AGENTSTOP_SRC or None),
                                 stdout=rf, stderr=subprocess.STDOUT,
                                 timeout=A.AGENT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        log(f"[{arm}] idx={idx} agent hit the {A.AGENT_TIMEOUT_S}s wall")
    dt = int(time.time() - t0)

    try:
        diff = subprocess.run(
            ["docker", "exec", cid, "bash", "-lc",
             "cd /testbed && git add -A && git diff --cached"],
            capture_output=True, text=True, timeout=120)
        patch = diff.stdout
    except Exception as e:
        log(f"[{arm}] idx={idx} diff FAIL: {e}")
        patch = ""
    pred = {"instance_id": instance_id,
            "model_name_or_path": a["pred_name"],
            "model_patch": patch}
    tmp = pred_path + ".tmp"
    json.dump(pred, open(tmp, "w"))
    os.replace(tmp, pred_path)
    log(f"[{arm}] idx={idx} DONE rc={rc} in {dt}s patch={len(patch)} chars")
    try:
        docker_env.cleanup()
    except Exception:
        pass
    return "done"


def progress(arm: str, **kw) -> None:
    p = f"{A.ARMS[arm]['outdir']}/progress_gpu{ARGS.gpu}.json"
    kw.update(arm=arm, gpu=ARGS.gpu, t=time.strftime("%F %T"))
    tmp = p + ".tmp"
    json.dump(kw, open(tmp, "w"), indent=1)
    os.replace(tmp, p)


# --------------------------------------------------------------------- main
def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--indices", default=None,
                    help="comma-separated manifest indices this GPU owns "
                         "(the same list for every arm)")
    ap.add_argument("--shard", default=None,
                    help="shard_gpu<G>.json from plan_shards.py: PER-ARM index "
                         "lists. Useful when a partial re-run leaves the arms "
                         "owing different instances (plan_shards.py computes "
                         "each arm's pending set from what already has a "
                         "prediction.json).")
    ap.add_argument("--arms", default=",".join(A.ARM_ORDER),
                    help="arms to run, in order (default: all four)")
    ap.add_argument("--legacy-mode", action="store_true",
                    help="pass --legacy-mode to every SealKV server (selects the "
                         "production code paths; see arms.py server_cmd())")
    ARGS = ap.parse_args()

    if (ARGS.shard is None) == (ARGS.indices is None):
        log("give exactly one of --shard or --indices")
        return 2
    if ARGS.shard:
        sh = json.load(open(ARGS.shard))
        work = {k: list(v) for k, v in sh["work"].items()}
        arm_list = [x for x in (sh.get("arms") or ARGS.arms.split(",")) if x in work]
        indices = sorted({i for v in work.values() for i in v})
    else:
        arm_list = [x for x in ARGS.arms.split(",") if x]
        idx_list = [int(x) for x in ARGS.indices.split(",") if x != ""]
        work = {arm: idx_list for arm in arm_list}
        indices = idx_list
    for arm in arm_list:
        if arm not in A.ARMS:
            log(f"unknown arm {arm!r}; known: {list(A.ARMS)}")
            return 2
    manifest = json.load(open(f"{A.PROMPT_BASE}/manifest.json"))
    have = {m["idx"] for m in manifest}
    missing = [i for i in indices if i not in have]
    if missing:
        log(f"manifest is missing indices {missing[:8]}...; run prep_manifest.py")
        return 2
    log(f"shard: {len(indices)} distinct instances {indices[0]}..{indices[-1]}; "
        + ", ".join(f"{a_}:{len(work[a_])}" for a_ in arm_list))

    rc_all = 0
    for arm in arm_list:
        arm_idx = work.get(arm, [])
        if not arm_idx:
            log(f"[{arm}] nothing owed on this gpu, skipping")
            continue
        t_arm = time.time()
        server, lf = launch_server(arm)
        if server is None:
            progress(arm, state="server_failed", done=0, total=len(arm_idx))
            rc_all = 1
            continue          # a dead server on one arm must not lose the others
        tally = {}
        try:
            for n, idx in enumerate(arm_idx, 1):
                if _has_pred(arm, idx):
                    r = "skip"
                elif not try_claim(arm, idx):
                    r = "claimed"                  # a live worker elsewhere has it
                else:
                    try:
                        r = run_task(arm, idx, manifest)
                    except Exception as e:
                        log(f"[{arm}] idx={idx} EXC: {e}")
                        r = "exc"
                tally[r] = tally.get(r, 0) + 1
                progress(arm, state="running", done=n, total=len(arm_idx),
                         last_idx=idx, tally=tally,
                         elapsed_s=int(time.time() - t_arm))
            # Retry rounds, with the server still up: an instance that failed (for example on a
            # Docker pull limit) is retried after a wait rather than dropped from the arm.
            for rnd in range(RETRY_ROUNDS):
                gaps_free = [i for i in arm_idx if not _has_pred(arm, i)
                             and claim_state(arm, i) in ("free", "stale", "mine")]
                gaps_other = [i for i in arm_idx if not _has_pred(arm, i)
                              and claim_state(arm, i) == "other"]
                if not gaps_free and not gaps_other:
                    break
                if gaps_free:
                    log(f"[{arm}] retry round {rnd+1}/{RETRY_ROUNDS}: {len(gaps_free)} gaps "
                        f"{gaps_free[:6]}{'...' if len(gaps_free) > 6 else ''}; waiting "
                        f"{RETRY_WAIT_S}s for the pull budget to refill")
                    progress(arm, state="retry_wait", done=len(arm_idx) - len(gaps_free) - len(gaps_other),
                             total=len(arm_idx), gaps=len(gaps_free), in_flight_elsewhere=len(gaps_other),
                             round=rnd + 1, tally=tally, elapsed_s=int(time.time() - t_arm))
                    time.sleep(RETRY_WAIT_S)
                    for idx in gaps_free:
                        if _has_pred(arm, idx) or not try_claim(arm, idx):
                            continue
                        try:
                            r = run_task(arm, idx, manifest)
                        except Exception as e:
                            log(f"[{arm}] idx={idx} retry EXC: {e}")
                            r = "exc"
                        tally[f"retry_{r}"] = tally.get(f"retry_{r}", 0) + 1
                        progress(arm, state="retrying", done=len(arm_idx) - len(gaps_free),
                                 total=len(arm_idx), last_idx=idx, round=rnd + 1,
                                 tally=tally, elapsed_s=int(time.time() - t_arm))
                else:
                    # everything left is running on other workers; they will finish it
                    # or their claims will go stale (then a later round takes it)
                    log(f"[{arm}] {len(gaps_other)} instance(s) in flight on other workers; "
                        f"polling {POLL_OTHERS_S}s (round {rnd+1}/{RETRY_ROUNDS})")
                    progress(arm, state="waiting_others", done=len(arm_idx) - len(gaps_other),
                             total=len(arm_idx), in_flight_elsewhere=len(gaps_other),
                             round=rnd + 1, tally=tally, elapsed_s=int(time.time() - t_arm))
                    time.sleep(POLL_OTHERS_S)
        finally:
            kill_server(server, lf, arm)
        left = [i for i in arm_idx if not _has_pred(arm, i) and claim_state(arm, i) != "other"]
        elsewhere = [i for i in arm_idx if not _has_pred(arm, i) and claim_state(arm, i) == "other"]
        if left:
            log(f"[{arm}] STILL MISSING {len(left)} instances after retries: {left}")
        if elsewhere:
            log(f"[{arm}] {len(elsewhere)} instances left running on other workers: {elsewhere}")
        progress(arm, state="arm_done", done=len(arm_idx) - len(left),
                 total=len(arm_idx), missing=left,
                 tally=tally, elapsed_s=int(time.time() - t_arm))
        log(f"[{arm}] ARM_DONE in {int(time.time()-t_arm)}s tally={tally}")
    log("WORKER_DONE")
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
