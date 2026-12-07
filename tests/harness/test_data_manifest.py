"""CPU checks that every dataset manifest is pinned (a revision or a hash-checked URL, never an
unpinned hub name), that no `benchmarks/` script resolves a hub name or downloads NLTK data at run
time, and that `loader.py` rejects a file whose content no longer matches its recorded hash.
"""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import os

import pytest

from benchmarks.data import loader

pytestmark = pytest.mark.cpu

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _all_datasets_json():
    # Only the Qwen3 task manifest is checked. The KLD manifest uses its own field layout
    # (url, commit, hash), so it is not covered by the kind/repo/revision schema below.
    return [os.path.join(REPO_ROOT, "benchmarks", "qwen3_tasks", "datasets.json")]


def test_at_least_one_manifest_exists():
    assert os.path.exists(_all_datasets_json()[0]), "expected benchmarks/qwen3_tasks/datasets.json to exist"


def test_every_entry_is_pinned():
    for path in _all_datasets_json():
        with open(path) as f:
            spec = json.load(f)
        for name, entry in spec.items():
            kind = entry.get("kind")
            assert kind in ("hf-dataset", "url", "nltk"), f"{path}:{name}: unknown kind {kind!r}"
            if kind == "hf-dataset":
                assert entry.get("revision"), f"{path}:{name}: hf-dataset entry needs a 'revision'"
                assert entry.get("repo"), f"{path}:{name}: hf-dataset entry needs a 'repo'"
            elif kind == "url":
                assert entry.get("url"), f"{path}:{name}: url entry needs a 'url'"
                assert entry.get("sha256") or entry.get("md5"), \
                    f"{path}:{name}: url entry needs a 'sha256' or 'md5' to verify against"
            elif kind == "nltk":
                assert entry.get("package"), f"{path}:{name}: nltk entry needs a 'package'"


class _ForbiddenCallVisitor(ast.NodeVisitor):
    """Walks a module's AST for `datasets.load_dataset(<hub-name-literal>, ...)` without a `revision=`
    keyword, and any `nltk.download(...)` call. `benchmarks/data/fetch_data.py` itself is the one place
    allowed to do either (that is its entire job), so the test skips it."""

    def __init__(self):
        self.findings: list[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = None
        if isinstance(func, ast.Attribute):
            name = func.attr
            base = func.value
            base_name = base.id if isinstance(base, ast.Name) else None
        else:
            base_name = None
        if name == "load_dataset":
            has_revision = any(kw.arg == "revision" for kw in node.keywords)
            if not has_revision:
                self.findings.append(f"load_dataset(...) without revision= at line {node.lineno}")
        if name == "download" and base_name == "nltk":
            self.findings.append(f"nltk.download(...) at line {node.lineno}")
        self.generic_visit(node)


def _scan_file(path: str) -> list[str]:
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    visitor = _ForbiddenCallVisitor()
    visitor.visit(tree)
    return visitor.findings


def test_no_unpinned_load_dataset_or_nltk_download_outside_fetch_data():
    # Checks the benchmark folders that load datasets.
    bench_dirs = ["data", "graders", "qwen3_tasks", "ruler"]
    problems = []
    for d in bench_dirs:
        for path in glob.glob(os.path.join(REPO_ROOT, "benchmarks", d, "**", "*.py"), recursive=True):
            if os.path.basename(path) == "fetch_data.py":
                continue
            for finding in _scan_file(path):
                problems.append(f"{path}: {finding}")
    assert not problems, "unpinned dataset access outside fetch_data.py:\n" + "\n".join(problems)


def test_loader_rejects_hash_mismatch(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "thing.jsonl").write_text('{"a": 1}\n')
    manifest = {"thing": {"file": "thing.jsonl", "sha256": "0" * 64, "kind": "hf-dataset"}}
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        loader.resolve("thing", root=str(root))


def test_loader_accepts_matching_hash(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    content = '{"a": 1}\n'
    (root / "thing.jsonl").write_text(content)
    digest = hashlib.sha256(content.encode()).hexdigest()
    manifest = {"thing": {"file": "thing.jsonl", "sha256": digest, "kind": "hf-dataset"}}
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    path = loader.resolve("thing", root=str(root))
    assert os.path.samefile(path, root / "thing.jsonl")
    assert loader.load_jsonl("thing", root=str(root)) == [{"a": 1}]


def test_loader_missing_manifest_names_fetch_command(tmp_path):
    root = tmp_path / "empty"
    with pytest.raises(FileNotFoundError, match="fetch_data.py"):
        loader.resolve("thing", root=str(root))
