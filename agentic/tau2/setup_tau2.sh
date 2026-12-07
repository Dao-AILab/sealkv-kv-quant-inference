#!/usr/bin/env bash
# Build the venv that runs the tau2-bench agent and user-simulator client
# (tau2_worker.py) and the analysis script (analyze.py).
# CPU-only and network-only: no GPU is touched here.
#
# What it does, in order:
#   1. creates a Python 3.12 venv at --venv (default ./venv-tau2)
#   2. installs requirements/tau2.txt
#   3. clones tau2-bench (github.com/sierra-research/tau2-bench) at the pinned
#      commit fc0055dc4e0a316c3f83133267fbd6faaa770992 (tag v1.0.1) into
#      upstream/tau2-bench
#   4. applies patches/tau2_nl_judge_env.patch (see patches/README.md)
#   5. installs it editable
#
# Usage:  ./setup_tau2.sh [--venv PATH]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

VENV="$HERE/venv-tau2"
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

TAU2_COMMIT="fc0055dc4e0a316c3f83133267fbd6faaa770992"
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
venv (tau2-bench's editable install requires 3.12; a newer system python3
will fail partway through with a confusing "requires a different Python"
pip error instead of this message).

Install one of:
  - uv (recommended): https://docs.astral.sh/uv/getting-started/installation/
  - python3.12 (e.g. `apt install python3.12-venv`, pyenv, or your OS's package)

If uv is already installed but this still fires, it is likely a PATH problem,
not a missing install: a bare non-interactive `ssh host 'bash setup_tau2.sh'`
runs a NON-login shell, which does not source the profile that puts
$HOME/.local/bin (uv's default install location) on PATH. Either invoke this
script from a login shell (`ssh host bash -lc '.../setup_tau2.sh'`) or add
uv's directory to PATH explicitly before running this script.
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

echo "== installing requirements/tau2.txt =="
$PIP -r "$REPO_ROOT/requirements/tau2.txt"

echo "== tau2-bench @ $TAU2_COMMIT (tag v1.0.1) =="
if [ ! -d "$UP/tau2-bench" ]; then
  git clone --quiet https://github.com/sierra-research/tau2-bench.git "$UP/tau2-bench"
fi
git -C "$UP/tau2-bench" fetch --quiet origin "$TAU2_COMMIT" || true
git -C "$UP/tau2-bench" checkout --quiet "$TAU2_COMMIT"

echo "== applying patches/tau2_nl_judge_env.patch =="
if git -C "$UP/tau2-bench" apply --check "$HERE/patches/tau2_nl_judge_env.patch" 2>/dev/null; then
  git -C "$UP/tau2-bench" apply "$HERE/patches/tau2_nl_judge_env.patch"
elif git -C "$UP/tau2-bench" diff --quiet -- src/tau2/config.py; then
  git -C "$UP/tau2-bench" apply "$HERE/patches/tau2_nl_judge_env.patch"
else
  echo "patch already applied or checkout already modified; leaving as-is" >&2
fi

$PIP -e "$UP/tau2-bench"

echo "== upstream tree check =="
STAT=$(git -C "$UP/tau2-bench" diff --stat "$TAU2_COMMIT")
echo "$STAT"
FILES=$(echo "$STAT" | head -n -1 | awk -F'|' '{print $1}' | sed 's/ *$//;s/^ *//')
if [ "$FILES" = "src/tau2/config.py" ]; then
  echo "matches patches/README.md: exactly src/tau2/config.py differs from $TAU2_COMMIT"
else
  echo "UNEXPECTED diff from $TAU2_COMMIT: $FILES" >&2
  exit 1
fi

echo "== version check =="
"$PY" - <<'PY'
import tau2  # noqa: F401
from tau2.config import DEFAULT_LLM_NL_ASSERTIONS
print(f"tau2 importable ({tau2.__file__})")
print(f"DEFAULT_LLM_NL_ASSERTIONS = {DEFAULT_LLM_NL_ASSERTIONS!r} (gpt-4.1-2025-04-14 unless TAU2_NL_JUDGE_MODEL is set)")
print("SETUP_TAU2_OK")
PY
