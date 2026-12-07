"""Read a dataset file that ``fetch_data.py`` already downloaded and hash-verified.

Workers never call ``datasets.load_dataset`` or any other Hub-resolving function at run time. An offline
run can fail to resolve a pinned revision, or silently pick up a different cached snapshot. Each read
goes through :func:`resolve`, which re-checks the file's SHA-256 against ``<root>/MANIFEST.json``.
A missing or mismatched file raises with the ``fetch_data.py`` command that restores it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from typing import Any


def _manifest_path(root: str) -> str:
    return os.path.join(root, "MANIFEST.json")


def _load_manifest(root: str) -> dict:
    path = _manifest_path(root)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no {path}: run `python benchmarks/data/fetch_data.py --all --root {root}` "
            "(or --root <this root> with the specific dataset names) before running a worker."
        )
    with open(path) as f:
        return json.load(f)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(name: str, root: str = "outputs/data") -> str:
    """Return the verified local path for the manifest entry ``name`` (see
    ``benchmarks/*/datasets.json``). Raises with a fetch command if the file is missing or its hash
    no longer matches the manifest."""
    manifest = _load_manifest(root)
    entry = manifest.get(name)
    if entry is None:
        raise KeyError(
            f"{name!r} is not in {_manifest_path(root)}; run "
            f"`python benchmarks/data/fetch_data.py {name} --root {root}` first."
        )
    path = os.path.join(root, entry["file"])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is listed in the manifest but missing on disk; re-run "
            f"`python benchmarks/data/fetch_data.py {name} --root {root}`."
        )
    got = _sha256(path)
    want = entry["sha256"]
    if got != want:
        raise ValueError(
            f"{path} does not match its manifest SHA-256 (got {got}, want {want}); re-run "
            f"`python benchmarks/data/fetch_data.py {name} --root {root}` to refetch it."
        )
    return path


def load_jsonl(name: str, root: str = "outputs/data") -> list[dict[str, Any]]:
    path = resolve(name, root)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_csv(name: str, root: str = "outputs/data") -> list[dict[str, Any]]:
    path = resolve(name, root)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_text(name: str, root: str = "outputs/data") -> str:
    path = resolve(name, root)
    with open(path, encoding="utf-8") as f:
        return f.read()
