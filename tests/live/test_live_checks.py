"""pytest wrapper around the standalone live verification scripts in this directory
(``verify_sealkv_live.py``, ``verify_niah.py``, ``verify_slots.py``,
``verify_kernel_sensitivity.py``, ``stress_vllm_sealkv.py``, ``release_live_checks.py``). Run
``pytest tests/live`` to get one pass/fail result per script.

Each test starts a real vLLM engine in a SUBPROCESS, so a refused or crashed engine cannot
affect the next test. A test asserts on the subprocess's exit code and its last JSON line. The
width (SEALKV_KBITS / SEALKV_VBITS) and the model (SEALKV_LIVE_MODEL, default
``Qwen/Qwen3-0.6B``) come from the environment.

K2V2 model choice: the NIAH, slots and stress-test shadow checks run K2V2 on a larger model by
default (SEALKV_LIVE_MODEL_K2V2_CONTENT and SEALKV_LIVE_MODEL_K2V2_SHADOW, default
``Qwen/Qwen3-8B``). K2V2 (2-bit K and 2-bit V) is below its quality range on the 0.6B model,
so these checks would fail for model-capacity reasons rather than plugin defects. The
assertions are the same for every model. K4V4 and K4V2 run on SEALKV_LIVE_MODEL. In the stress
test, the K2V2 shadow max is reported but not gated; the shadow median is gated.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.live

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("SEALKV_LIVE_MODEL", "Qwen/Qwen3-0.6B")
KBITS = int(os.environ.get("SEALKV_KBITS", "4"))
VBITS = int(os.environ.get("SEALKV_VBITS", "4"))
ARM = "k2v2" if KBITS == 2 else ("k4v2" if VBITS == 2 else "k4v4")
TIMEOUT = int(os.environ.get("SEALKV_LIVE_TIMEOUT", "1200"))
# K2V2 NIAH and slots content checks only (see the module docstring).
K2V2_CONTENT_MODEL = os.environ.get("SEALKV_LIVE_MODEL_K2V2_CONTENT", "Qwen/Qwen3-8B")
# K2V2 stress-test shadow sub-mode only (see the module docstring). The other sub-modes keep
# running MODEL, since they test serving and batching rather than reconstruction accuracy.
K2V2_SHADOW_MODEL = os.environ.get("SEALKV_LIVE_MODEL_K2V2_SHADOW", "Qwen/Qwen3-8B")


def _script(name):
    return os.path.join(HERE, name)


def _run(args, timeout=TIMEOUT, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, *args], cwd=HERE, env=env, capture_output=True,
                          text=True, timeout=timeout)


def _last_json_line(stdout, prefix):
    for line in reversed(stdout.splitlines()):
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


def test_server_start_health_and_completion():
    """``python -m sealkv_vllm.serve``: the three self-check lines print (plugin installed,
    engine config OK, model OK), ``/health`` returns 200, and one completion request returns
    text -- the server-side counterpart to the offline LLM checks."""
    import socket
    import time
    import urllib.request

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = dict(os.environ)
    cmd = [sys.executable, "-m", "sealkv_vllm.serve", "--kv", "sealkv", "--model", MODEL,
          "--max-model-len", "2048", "--max-num-seqs", "2", "--port", str(port)]
    proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    lines = []
    deadline = time.time() + TIMEOUT
    health_ok = False
    try:
        while time.time() < deadline and proc.poll() is None:
            line = proc.stdout.readline()
            if not line:
                continue
            lines.append(line)
            if "Application startup complete" in line or "Uvicorn running" in line:
                for _ in range(30):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                            health_ok = r.status == 200
                        break
                    except Exception:
                        time.sleep(1)
                break
        joined = "".join(lines)
        assert proc.poll() is None, f"server exited early:\n{joined[-4000:]}"
        assert "plugin installed:" in joined, joined[-4000:]
        assert "ENGINE CONFIG OK:" in joined, joined[-4000:]
        assert "MODEL OK:" in joined, joined[-4000:]
        assert health_ok, "GET /health did not return 200:\n" + joined[-2000:]
        body = json.dumps({"model": MODEL, "prompt": "Say hello in one word.", "max_tokens": 4,
                           "temperature": 0.0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            comp = json.loads(r.read())
        assert comp["choices"][0]["text"] is not None
    finally:
        import signal
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graphs"])
def test_verify_sealkv_live(graphs):
    """T1-T6 of verify_sealkv_live.py, default mode, this width, both eager and with
    CUDA graphs (T4's ablations are only meaningful under --eager; both are still run so a
    graph-mode regression that breaks T1-T3/T5/T6 is caught too)."""
    args = [_script("verify_sealkv_live.py"), "--arm", ARM, "--model", MODEL, "--n", "2", "--gen", "16",
           "--prompt-tok", "2000"]
    if not graphs:
        args.append("--eager")
    p = _run(args)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    res = _last_json_line(p.stdout, "VERIFY ")
    assert res is not None, p.stdout[-2000:]
    # T1: the fused kernel was entered. Eager mode re-enters forward() once per layer per decode
    # step. There are GEN-1 decode steps (the first token comes from prefill), so the count is
    # one step below LAYERS * GEN; allow for that. Under CUDA graphs, replayed steps never
    # re-enter Python, so only > 0 is meaningful.
    assert res["T1_decode_forward_calls"] > 0, "the fused kernel was never called (T1)"
    if not graphs:
        assert res["T1_decode_forward_calls"] >= res["T1_expected_calls_ge"] * 0.9
    assert abs(res["T2_store_total_MiB"] - res["T2_analytic_coded_MiB"]) < res["T2_store_total_MiB"] * 0.05
    assert res["T2_store_total_MiB"] < res["T2_bf16_equivalent_MiB"]
    assert all(f > 0 for f in res["T3_sealed_fraction"]) or res["T3_L_per_slot"][0] < 384
    if not graphs:      # ablations only meaningful without CUDA-graph replay
        for name, abl in res["T4"].items():
            assert abl["identical_sequences"] < abl["of"], f"{name}: ablation had NO effect"
    assert res["T5_restore_identical"] == res["T5_of"]


def test_verify_sealkv_live_legacy_mode():
    """The same verification with --legacy-mode: the plugin still passes T1-T3, T5 and T6."""
    args = [_script("verify_sealkv_live.py"), "--arm", ARM, "--model", MODEL, "--n", "2", "--gen", "16",
           "--prompt-tok", "2000", "--eager", "--legacy-mode"]
    p = _run(args)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    res = _last_json_line(p.stdout, "VERIFY ")
    assert res is not None and res["legacy_mode"] is True
    assert res["resolved_mode"]["prefill_attn"] == "sdpa"
    assert res["T5_restore_identical"] == res["T5_of"]


def test_verify_niah():
    """K2V2 uses K2V2_CONTENT_MODEL, not MODEL (see the module docstring). This is a
    model-output check, and K2V2 is below its quality range on the 0.6B default model."""
    model = K2V2_CONTENT_MODEL if ARM == "k2v2" else MODEL
    p = _run([_script("verify_niah.py"), "--arm", ARM, "--model", model, "--tokens", "3000"])
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    res = _last_json_line(p.stdout, "NIAH ")
    assert res is not None
    assert res["needle_found"], res["answer_text"]
    assert res["needle_in_sealed_middle"] or res["L"][0] < 384


def test_verify_niah_ablation_breaks_retrieval():
    model = K2V2_CONTENT_MODEL if ARM == "k2v2" else MODEL
    p = _run([_script("verify_niah.py"), "--arm", ARM, "--model", model, "--tokens", "3000",
             "--ablate-kc"])
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    res = _last_json_line(p.stdout, "NIAH ")
    assert res is not None
    if res["needle_in_sealed_middle"]:
        assert not res["needle_found"], "randomising the K codes did not break retrieval"


def test_verify_slots():
    """K2V2 uses K2V2_CONTENT_MODEL, not MODEL (see the module docstring)."""
    model = K2V2_CONTENT_MODEL if ARM == "k2v2" else MODEL
    p = _run([_script("verify_slots.py"), "--arm", ARM, "--model", model, "--tokens", "2500"])
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    res = _last_json_line(p.stdout, "SLOTS ")
    assert res is not None
    assert res["all_rows_correct"] and res["all_rows_correct_run2"]
    assert not res["any_cross_contamination"] and not res["any_cross_contamination_run2"]


def test_verify_kernel_sensitivity():
    p = _run([_script("verify_kernel_sensitivity.py"), "--arm", ARM, "--model", MODEL, "--n", "2",
             "--prompt-tok", "2000"])
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    res = _last_json_line(p.stdout, "SENSITIVITY ")
    assert res is not None
    assert res["determinism"] == 0.0
    for name, s in res["sensitivity"].items():
        assert not s["bit_identical"], f"{name}: the kernel does not read this input"


def test_stress_vllm_sealkv_all(tmp_path):
    """K2V2's shadow sub-mode runs against K2V2_SHADOW_MODEL via --shadow-model (see the module
    docstring). graph/eager/eager2/nocompile/bf16 run on MODEL."""
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    out = str(tmp_path / "stress")
    args = [_script("stress_vllm_sealkv.py"), "--gpu-id", gpu_id, "--mode", "all",
           "--model", MODEL, "--out", out]
    if ARM == "k2v2":
        args += ["--shadow-model", K2V2_SHADOW_MODEL]
    p = _run(args, timeout=TIMEOUT * 2)
    assert p.returncode == 0, p.stdout[-6000:] + p.stderr[-4000:]
    assert "[stress] PASS" in p.stdout, p.stdout[-4000:]


def test_release_live_checks_all(tmp_path):
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    out = str(tmp_path / "release")
    p = _run([_script("release_live_checks.py"), "--gpu-id", gpu_id, "--check", "all",
             "--model", MODEL, "--out", out], timeout=TIMEOUT * 2)
    assert p.returncode == 0, p.stdout[-6000:] + p.stderr[-4000:]
    assert "[release-live] PASS" in p.stdout, p.stdout[-4000:]


@pytest.mark.heavy(cmd="tests/live/verify_sealkv_live.py --arm k4v4 --model Qwen/Qwen3-8B "
                       "--n 4 --gen 48 --prompt-tok 15768 [--eager] [--legacy-mode]",
                   runtime="minutes, one H100, ~16 GB weights")
def test_verify_sealkv_live_8b_k4v4():
    """Heavy check: Qwen3-8B, K4V4. The stored size must match the analytic coded size within
    1.4 MiB, with graphs and with --eager, default and --legacy-mode."""
    assert KBITS == 4 and VBITS == 4, "the 8b heavy check is K4V4 only"
    model = os.environ.get("SEALKV_LIVE_MODEL_8B", "Qwen/Qwen3-8B")
    for extra in ([], ["--eager"], ["--eager", "--legacy-mode"]):
        p = _run([_script("verify_sealkv_live.py"), "--arm", "k4v4", "--model", model,
                 "--n", "4", "--gen", "48", "--prompt-tok", "15768", *extra], timeout=TIMEOUT * 3)
        assert p.returncode == 0, (extra, p.stdout[-6000:] + p.stderr[-4000:])
        res = _last_json_line(p.stdout, "VERIFY ")
        assert res is not None
        analytic = res["T2_analytic_coded_MiB"]
        assert abs(res["T2_store_total_MiB"] - analytic) < 1.4, (extra, res["T2_store_total_MiB"], analytic)
