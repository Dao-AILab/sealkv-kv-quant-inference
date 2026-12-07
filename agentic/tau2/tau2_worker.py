#!/usr/bin/env python3
"""One agent slot (one GPU, one vLLM agent server, one paired user-sim) of a
tau2-bench study, for one --domain (airline or retail).

Loop: claim the next work unit from the shared EFS queue (arms in order
bf16 -> k4v4 -> k4v2 -> k2v2; BF16 first, then a gate unit per arm), bring up
the arm's server when the arm changes, run `tau2 run` for the unit, summarise
the results into a `.done` file, evaluate the gate for gate units. Several
workers on several boxes share one queue via O_EXCL claim files on EFS (same
mechanism as swebench/gpu_worker.py's "work claims").

Queue layout: $TAU2_RES/queue/<domain>/<arm>/<unit>.json | .claim | .done |
.failed; gates in $TAU2_RES/gates/<domain>/.
"""
from __future__ import annotations
import argparse, glob, json, os, shutil, signal, socket, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tau2_arms as A

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TAU2_RES", os.path.expanduser("~/.cache/sealkv/tau2_results"))
REPO = os.environ.get("TAU2_REPO", os.path.join(HERE, "upstream", "tau2-bench"))
TAU2_BIN = os.environ.get("TAU2_BIN", "tau2")
SIMS_DIR = os.environ.get("TAU2_SIMS_DIR", os.path.join(REPO, "data", "simulations"))
HOST = socket.gethostname()
STALE_S = 2 * 3600            # a claim without heartbeat for this long is considered dead
HEARTBEAT_S = 60
INFRA = {"infrastructure_error", "unexpected_error", "timeout"}
PARSEFAIL = {"agent_error", "too_many_errors", "unexpected_error", "context_window_exceeded"}

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["airline", "retail"])
ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--usersim-port", type=int, required=True)
ap.add_argument("--box", default=HOST)
ap.add_argument("--concurrency", type=int, default=A.MAX_NUM_SEQS)
ap.add_argument("--sim-timeout", type=int, default=3600, help="per-simulation wallclock cap passed to tau2 (identical for all arms)")
ap.add_argument("--legacy-mode", action="store_true", help="pass --legacy-mode to every SealKV server")
ARGS = ap.parse_args()
DOMAIN = ARGS.domain
TAG = f"{ARGS.box}/gpu{ARGS.gpu}"
Q, GATES, LOGD, SRVD = f"{RES}/queue/{DOMAIN}", f"{RES}/gates/{DOMAIN}", f"{RES}/logs", f"{RES}/servers"
for d in (Q, GATES, LOGD, SRVD, f"{RES}/alerts"):
    os.makedirs(d, exist_ok=True)
WLOG = open(f"{LOGD}/worker_{ARGS.box}_gpu{ARGS.gpu}.log", "a")


def log(msg):
    line = f"[{time.strftime('%FT%TZ', time.gmtime())} {TAG}] {msg}"
    print(line, flush=True); WLOG.write(line + "\n"); WLOG.flush()


def alert(msg):
    log("ALERT " + msg)
    open(f"{RES}/alerts/{ARGS.box}_gpu{ARGS.gpu}_{int(time.time())}.txt", "w").write(msg + "\n")


def is_gate(unit: str) -> bool:
    return unit.endswith("__gate")


# ------------------------------------------------------------------------------------------------- queue primitives
def units(arm):
    """ordered unit names of an arm: the gate first, then t000..t<N-1>"""
    names = [os.path.basename(p)[:-5] for p in glob.glob(f"{Q}/{arm}/*.json")]
    return sorted(names, key=lambda n: (0 if is_gate(n) else 1, n))


def state(arm, unit):
    if os.path.exists(f"{Q}/{arm}/{unit}.done"):
        return "done"
    if os.path.exists(f"{Q}/{arm}/{unit}.failed"):
        return "failed"
    c = f"{Q}/{arm}/{unit}.claim"
    if os.path.exists(c):
        try:
            age = time.time() - os.stat(c).st_mtime
        except FileNotFoundError:
            return "pending"
        return "claimed" if age < STALE_S else "stale"
    return "pending"


def try_claim(arm, unit):
    c = f"{Q}/{arm}/{unit}.claim"
    if state(arm, unit) == "stale":
        try:
            os.rename(c, c + f".stale.{int(time.time())}")
            log(f"took over stale claim {arm}/{unit}")
        except FileNotFoundError:
            pass
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump({"box": ARGS.box, "gpu": ARGS.gpu, "pid": os.getpid(), "t": time.time()}, f)
    return True


def arm_done(arm):
    us = units(arm)
    return bool(us) and all(state(arm, u) == "done" for u in us)


def arm_exhausted(arm):
    """nothing left to claim (every unit done/claimed/failed)"""
    return all(state(arm, u) in ("done", "claimed", "failed") for u in units(arm))


def gate_unit(arm):
    return A.unit_name(DOMAIN, arm, "gate")


def gate_state(arm):
    g = gate_unit(arm)
    if os.path.exists(f"{GATES}/{g}.ok"):
        return "ok"
    if os.path.exists(f"{GATES}/{g}.fail"):
        return "fail"
    return "pending"


def arm_available(i, arm):
    """may units of arm #i be claimed at all (ordering invariants)"""
    if i == 0:
        return True
    if not arm_done(A.ARM_ORDER[0]):
        return False                      # BF16 first: quantized arms only after the BF16 full run completes
    prev = A.ARM_ORDER[i - 1]
    return i == 1 or arm_exhausted(prev)  # move on when the previous arm has nothing left to claim


def hint_arm():
    """the arm this worker will most likely run next: first arm (in order) that still has pending units"""
    for arm in A.ARM_ORDER:
        if any(state(arm, u) in ("pending", "stale") for u in units(arm)):
            return arm
    return None


def next_unit():
    """-> ("run", arm, unit) | ("wait", why, hint_arm) | ("exit", why, None)"""
    for i, arm in enumerate(A.ARM_ORDER):
        if arm_done(arm):
            continue
        if not arm_available(i, arm):
            return ("wait", f"{arm} not yet available (BF16 first / previous arm still has unclaimed work)", arm)
        gs = gate_state(arm)
        if gs == "fail":
            return ("wait", f"gate {gate_unit(arm)} FAILED -- human decision needed; holding", None)
        for u in units(arm):
            st = state(arm, u)
            if st in ("done", "claimed", "failed"):
                continue
            if is_gate(u) or gs == "ok":
                if try_claim(arm, u):
                    return ("run", arm, u)
                continue
            return ("wait", f"{arm}: waiting for gate {gate_unit(arm)} ({gs})", arm)
        if any(state(arm, u) == "failed" for u in units(arm)):
            return ("wait", f"{arm} has FAILED units -- human decision needed; holding", None)
        continue
    if all(arm_done(a) for a in A.ARM_ORDER):
        return ("exit", "all arms complete", None)
    return ("wait", "all remaining units are claimed by other workers", hint_arm())


# ------------------------------------------------------------------------------------------------- servers
SRV = {"arm": None, "proc": None, "log": None}


def wait_health(port, proc, tries=480, interval=5):
    for _ in range(tries):
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(interval)
    return False


def kill_server():
    p = SRV["proc"]
    if p is None:
        return
    log(f"tearing down {SRV['arm']} server")
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        pass
    for _ in range(90):
        if p.poll() is not None:
            break
        time.sleep(1)
    if p.poll() is None:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        SRV["log"].close()
    except Exception:
        pass
    SRV.update(arm=None, proc=None, log=None)
    time.sleep(10)


def verify_server_log(arm, path):
    """Checks the self-check lines that `sealkv_vllm.serve` prints. A FATAL line means the plugin
    failed. SealKV arms must print "plugin installed:"; the BF16 arm must print
    "SealKV plugin NOT installed"."""
    txt = open(path, errors="replace").read()
    if "FATAL" in txt:
        return "sealkv_vllm.serve reported FATAL in its server log"
    if arm == "bf16":
        if "SealKV plugin NOT installed" not in txt:
            return "bf16 server: expected 'SealKV plugin NOT installed', not found"
    else:
        if "plugin installed:" not in txt:
            return f"{arm} wrapper: no 'plugin installed:' self-check line"
    return None


def ensure_server(arm):
    if SRV["arm"] == arm and SRV["proc"] is not None and SRV["proc"].poll() is None:
        return True
    kill_server()
    cmd = A.server_cmd(arm, ARGS.port, legacy_mode=ARGS.legacy_mode)
    env = A.server_env(arm, ARGS.gpu, os.environ.get("TAU2_TRITON_ROOT", os.path.expanduser("~/.cache/sealkv/tau2_local")))
    path = f"{SRVD}/{ARGS.box}_gpu{ARGS.gpu}_{DOMAIN}_{arm}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.log"
    lf = open(path, "a")
    lf.write("==== " + " ".join(cmd) + "\n==== env: " + json.dumps(
        {k: env[k] for k in sorted(env) if k.startswith(("SEALKV", "VLLM", "CUDA_VISIBLE", "HF_", "TRITON"))}) + "\n")
    lf.flush()
    log(f"launching {arm} server on gpu{ARGS.gpu} port {ARGS.port} -> {path}")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    SRV.update(arm=arm, proc=proc, log=lf)
    if not wait_health(ARGS.port, proc):
        alert(f"{arm} server failed to become healthy; see {path}")
        kill_server(); return False
    bad = verify_server_log(arm, path)
    if bad:
        alert(f"{arm} server self-check failed: {bad}; see {path}")
        kill_server(); return False
    facts = {"box": ARGS.box, "gpu": ARGS.gpu, "domain": DOMAIN, "arm": arm, "argv": cmd, "log": path,
             "t": time.strftime("%FT%TZ", time.gmtime())}
    for line in open(path, errors="replace"):
        if "injected" in line or "plugin installed" in line or "passthrough argv" in line:
            facts.setdefault("wrapper_lines", []).append(line.strip()[:600])
    with open(f"{SRVD}/facts_{DOMAIN}_{arm}.jsonl", "a") as f:
        f.write(json.dumps(facts) + "\n")
    log(f"{arm} server healthy and verified")
    return True


# ------------------------------------------------------------------------------------------------- tau2 runs
def summarize(results_path):
    r = json.load(open(results_path))
    sims = r.get("simulations", [])
    term = {}
    n_exec = n_succ = n_parse = 0
    per_task = {}
    for s in sims:
        tr = s.get("termination_reason"); term[tr] = term.get(tr, 0) + 1
        ri = s.get("reward_info")
        executed = ri is not None and tr not in INFRA
        succ = bool(executed and abs(float(ri.get("reward", 0.0)) - 1.0) <= 1e-6)
        n_exec += executed; n_succ += succ; n_parse += tr in PARSEFAIL
        per_task.setdefault(s.get("task_id"), []).append(
            {"trial": s.get("trial"), "executed": executed, "success": succ, "termination": tr})
    return {"n_sims": len(sims), "n_executed": n_exec, "n_success": n_succ, "n_parse_fail": n_parse,
            "pass_rate_executed": (n_succ / n_exec if n_exec else None), "termination": term, "per_task": per_task,
            "n_tasks": len(per_task), "results": results_path}


def run_unit(arm, unit):
    spec = json.load(open(f"{Q}/{arm}/{unit}.json"))
    save_to = unit                        # unit is already "<domain>__<arm>__<gate|t###>" (see make_queue.py)
    agent_args = {"temperature": 0.0, "api_base": f"http://127.0.0.1:{ARGS.port}/v1", "api_key": "dummy"}
    user_args = {"temperature": 0.0, "api_base": f"http://127.0.0.1:{ARGS.usersim_port}/v1", "api_key": "dummy",
                 "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    cmd = [TAU2_BIN, "run", "--domain", DOMAIN,
           "--agent-llm", f"openai/{A.SERVED_AGENT}", "--agent-llm-args", json.dumps(agent_args),
           "--user-llm", f"openai/{A.SERVED_USER}", "--user-llm-args", json.dumps(user_args),
           "--num-trials", str(spec["num_trials"]), "--max-steps", "300", "--max-concurrency", str(ARGS.concurrency),
           "--timeout", str(ARGS.sim_timeout), "--save-to", save_to, "--auto-resume"]
    if spec.get("task_ids"):
        cmd += ["--task-ids"] + [str(t) for t in spec["task_ids"]]
    else:
        cmd += ["--num-tasks", str(spec["num_tasks"])]
    # NL-assertion judge: this worker's user-sim server. Needs patches/tau2_nl_judge_env.patch
    # (a no-op without it). The judge must not vary with the arm under test, or it becomes a confound.
    env = dict(os.environ, OPENAI_API_KEY="dummy", TAU2_DATA_DIR=f"{REPO}/data",
               LITELLM_LOG="ERROR", PYTHONUNBUFFERED="1",
               TAU2_NL_JUDGE_MODEL="openai/usersim",
               TAU2_NL_JUDGE_API_BASE=f"http://127.0.0.1:{ARGS.usersim_port}/v1",
               TAU2_NL_JUDGE_API_KEY="dummy")
    tlog = f"{LOGD}/tau2_{DOMAIN}_{arm}_{unit}_{ARGS.box}_gpu{ARGS.gpu}.log"
    log(f"tau2 {arm}/{unit}: {spec} -> {save_to}")
    expected = spec["num_trials"] * (len(spec.get("task_ids") or []) or spec["num_tasks"])
    with open(tlog, "a") as lf:
        lf.write("==== " + " ".join(cmd) + "\n"); lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd=REPO)
        claim = f"{Q}/{arm}/{unit}.claim"
        while proc.poll() is None:
            time.sleep(HEARTBEAT_S)
            try:
                os.utime(claim, None)
            except FileNotFoundError:
                pass
            if SRV["proc"] is not None and SRV["proc"].poll() is not None:
                alert(f"{arm} server died during {unit}; killing tau2 run")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    pass
        rc = proc.wait()
    res = f"{SIMS_DIR}/{save_to}/results.json"
    if not os.path.exists(res):           # tau2 resolves DATA_DIR/simulations; tolerate the data/tau2 layout too
        alt = glob.glob(os.path.join(REPO, "data", "**", "simulations", save_to, "results.json"), recursive=True)
        if alt:
            res = alt[0]
    if rc != 0 or not os.path.exists(res):
        return None, f"tau2 exit {rc}, results {'present' if os.path.exists(res) else 'MISSING'} ({tlog})"
    summ = summarize(res)
    summ.update(domain=DOMAIN, arm=arm, unit=unit, box=ARGS.box, gpu=ARGS.gpu, expected_sims=expected,
                tau2_log=tlog, rc=rc)
    if summ["n_sims"] < expected:
        return summ, f"only {summ['n_sims']} of {expected} simulations recorded"
    return summ, None


def evaluate_gate(arm, unit, summ):
    """gate unit: parse failures ~ 0 (<= 1 of the sims); the 40-65% band is informational for the BF16 gate."""
    g = gate_unit(arm)
    ok = summ["n_parse_fail"] <= 1 and summ["n_executed"] >= 0.9 * summ["n_sims"]
    note = {"domain": DOMAIN, "arm": arm, "unit": unit, "n_sims": summ["n_sims"], "n_executed": summ["n_executed"],
            "n_parse_fail": summ["n_parse_fail"], "pass_rate": summ["pass_rate_executed"],
            "termination": summ["termination"], "verdict": "ok" if ok else "fail",
            "band_40_65": (summ["pass_rate_executed"] is not None and 0.40 <= summ["pass_rate_executed"] <= 0.65) if arm == "bf16" else None,
            "by": TAG, "t": time.strftime("%FT%TZ", time.gmtime())}
    json.dump(note, open(f"{GATES}/{g}.{'ok' if ok else 'fail'}", "w"), indent=1)
    log(f"GATE {g}: {'OK' if ok else 'FAIL'} {note}")
    if not ok:
        alert(f"gate {g} FAILED: {note}")
    if arm == "bf16" and note["band_40_65"] is False:
        alert(f"BF16 gate pass rate {summ['pass_rate_executed']} is outside the 40-65% sanity band (reported as-is, not tuned)")


def main():
    log(f"worker start: domain {DOMAIN}, port {ARGS.port}, usersim {ARGS.usersim_port}, concurrency {ARGS.concurrency}")
    idle_since = None
    prelaunch_fail_until = {}
    while True:
        r = next_unit()
        if r[0] == "exit":
            log(f"exit: {r[1]}"); break
        if r[0] == "wait":
            if idle_since is None:
                idle_since = time.time(); log(f"waiting: {r[1]}")
            elif time.time() - idle_since > 900:
                log(f"still waiting: {r[1]}"); idle_since = time.time()
            hint = r[2]
            if hint and SRV["arm"] != hint and time.time() > prelaunch_fail_until.get(hint, 0):
                log(f"pre-launching {hint} server while waiting")
                if not ensure_server(hint):
                    prelaunch_fail_until[hint] = time.time() + 1800
            time.sleep(30); continue
        idle_since = None
        _, arm, unit = r
        if not ensure_server(arm):
            os.rename(f"{Q}/{arm}/{unit}.claim", f"{Q}/{arm}/{unit}.claim.released.{int(time.time())}")
            log("server failure: released claim and exiting so the GPU can be inspected"); kill_server(); return 3
        summ, err = run_unit(arm, unit)
        if err:
            (summ or {}).update(error=err)
            json.dump(summ or {"domain": DOMAIN, "arm": arm, "unit": unit, "error": err},
                      open(f"{Q}/{arm}/{unit}.failed", "w"), indent=1)
            alert(f"{arm}/{unit} FAILED: {err}")
            if is_gate(unit):
                json.dump({"domain": DOMAIN, "arm": arm, "unit": unit, "verdict": "fail", "error": err},
                          open(f"{GATES}/{gate_unit(arm)}.fail", "w"))
            continue
        json.dump(summ, open(f"{Q}/{arm}/{unit}.done", "w"), indent=1)
        log(f"done {arm}/{unit}: sims={summ['n_sims']} executed={summ['n_executed']} "
            f"success={summ['n_success']} parse_fail={summ['n_parse_fail']} term={summ['termination']}")
        if is_gate(unit):
            evaluate_gate(arm, unit, summ)
    kill_server()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        kill_server()
