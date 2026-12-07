"""HumanEval grading: execute the model's completion against the task's own unit test, in a
subprocess (never in this process: model-written code is untrusted), with a timeout."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(response: str, entry_point: str) -> str:
    """Pull the completion out of a chat response: prefer a fenced ```python block that defines
    ``entry_point``; else the largest fenced block; else the raw response (the model answered
    without fences)."""
    blocks = _CODE_BLOCK_RE.findall(response)
    if not blocks:
        return response
    for block in blocks:
        if f"def {entry_point}" in block:
            return block
    return max(blocks, key=len)


def grade_humaneval(completion_code: str, test: str, entry_point: str, timeout: float = 15.0) -> bool:
    """Run ``completion_code`` followed by the task's ``test`` body and a ``check(entry_point)``
    call in a fresh Python subprocess; True iff it exits zero within ``timeout`` seconds."""
    program = completion_code + "\n" + test + f"\ncheck({entry_point})\n"
    path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(program)
            path = f.name
        result = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        return result.returncode == 0
    except Exception:
        return False
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
