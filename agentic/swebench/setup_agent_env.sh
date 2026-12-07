#!/usr/bin/env bash
# Build the venv that runs the SWE-bench-Verified agent scaffold (gpu_worker.py)
# and scores its predictions (score_arm.sh). CPU-only and network-only: no GPU
# and no Docker image pulls happen here.
#
# What it does, in order:
#   1. creates a Python 3.12 venv at --venv (default ./venv-swebench-agent)
#   2. installs requirements/swebench.txt, except the `swebench` package itself
#      (installed from the pinned source commit below)
#   3. clones SWE-bench at the pinned commit into upstream/SWE-bench and
#      installs it editable
#   4. clones AgentStop (public, MIT) at its pinned commit into
#      upstream/AgentStop and installs it editable
#
# SWE-bench is pinned to a commit, not the v4.1.0 tag. That commit is v4.1.0 plus one upstream fix
# (#518), and its tree matches the one the results were produced with. So no patch ships here (see
# the commit hash below).
#
# Usage:  ./setup_agent_env.sh [--venv PATH]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

VENV="$HERE/venv-swebench-agent"
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

SWEBENCH_COMMIT="f7bbbb2ccdf479001d6467c9e34af59e44a840f9"
AGENTSTOP_COMMIT="9625cb10d2add5d628e9bdc02538837f4f3fbf12"
UP="$HERE/upstream"
mkdir -p "$UP"

echo "== venv: $VENV =="
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 "$VENV"
  PIP="uv pip install --python $VENV/bin/python"
elif command -v python3.12 >/dev/null 2>&1; then
  python3.12 -m venv "$VENV"
  PIP="$VENV/bin/pip install"
else
  cat >&2 <<'EOF'
ERROR: neither 'uv' nor 'python3.12' is on PATH -- cannot build a Python 3.12
venv (SWE-bench's and AgentStop's editable installs require 3.12; a newer
system python3 will fail partway through with a confusing pip
dependency-resolution error instead of this message).

Install one of:
  - uv (recommended): https://docs.astral.sh/uv/getting-started/installation/
  - python3.12 (e.g. `apt install python3.12-venv`, pyenv, or your OS's package)

If uv is already installed but this still fires, it is likely a PATH problem,
not a missing install: a bare non-interactive `ssh host 'bash setup_agent_env.sh'`
runs a NON-login shell, which does not source the profile that puts
$HOME/.local/bin (uv's default install location) on PATH. Either invoke this
script from a login shell (`ssh host bash -lc '.../setup_agent_env.sh'`) or
add uv's directory to PATH explicitly before running this script.
EOF
  exit 1
fi
PY="$VENV/bin/python"

echo "== verifying the venv is Python 3.12.x =="
VER=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
if [ "$VER" != "3.12" ]; then
  echo "ERROR: $PY reports Python $VER, not 3.12.x. Delete $VENV and re-run" >&2
  echo "  after fixing the uv / python3.12 prerequisite described above." >&2
  exit 1
fi
echo "venv python: $VER (ok)"

echo "== installing requirements/swebench.txt (minus the swebench package itself) =="
grep -vE '^\s*swebench==' "$REPO_ROOT/requirements/swebench.txt" > /tmp/swebench_reqs_no_pkg.txt
$PIP -r /tmp/swebench_reqs_no_pkg.txt

echo "== SWE-bench @ $SWEBENCH_COMMIT (tag v4.1.0 + upstream fix #518) =="
if [ ! -d "$UP/SWE-bench" ]; then
  git clone --quiet https://github.com/SWE-bench/SWE-bench.git "$UP/SWE-bench"
fi
git -C "$UP/SWE-bench" fetch --quiet origin "$SWEBENCH_COMMIT" || true
git -C "$UP/SWE-bench" checkout --quiet "$SWEBENCH_COMMIT"
$PIP -e "$UP/SWE-bench"

echo "== AgentStop @ $AGENTSTOP_COMMIT (public, MIT) =="
if [ ! -d "$UP/AgentStop" ]; then
  git clone --quiet https://github.com/brave-experiments/AgentStop.git "$UP/AgentStop"
fi
git -C "$UP/AgentStop" fetch --quiet origin "$AGENTSTOP_COMMIT" || true
git -C "$UP/AgentStop" checkout --quiet "$AGENTSTOP_COMMIT"
$PIP -e "$UP/AgentStop"

echo "== pinning wrapt<2 (already in requirements/swebench.txt; enforced again in case a dep pulled a newer one) =="
$PIP 'wrapt<2'

echo "== upstream tree check =="
STAT=$(git -C "$UP/SWE-bench" diff --stat HEAD)
if [ -z "$STAT" ]; then
  echo "upstream/SWE-bench is an unmodified checkout of $SWEBENCH_COMMIT"
else
  echo "UNEXPECTED: upstream/SWE-bench has local modifications:" >&2
  echo "$STAT" >&2
  exit 1
fi

echo "== version check =="
"$PY" - <<'PY'
import importlib.metadata as m
import agentstop, minisweagent, swebench  # noqa: F401
mv = m.version("mini-swe-agent")
assert mv == "1.17.5", f"mini-swe-agent {mv} != 1.17.5"
print(f"agentstop: importable ({agentstop.__file__})")
print(f"mini-swe-agent: {mv}")
print(f"swebench: {m.version('swebench')} (from {swebench.__file__})")
print(f"wrapt: {m.version('wrapt')}")
print("SETUP_AGENT_ENV_OK")
PY
