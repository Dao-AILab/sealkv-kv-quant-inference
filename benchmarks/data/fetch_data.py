#!/usr/bin/env python3
"""Fetch and hash-verify the datasets named in the `benchmarks/*/datasets.json` manifests.

Each manifest maps a name to {"kind": "hf-dataset" | "url" | "nltk", ...}, with a pinned revision, URL
hash, or NLTK package. The script writes each file and records its SHA-256 in `<root>/MANIFEST.json`.
Workers read these files offline through `benchmarks/data/loader.py`, which re-checks the hash on every
read. Only this script contacts the Hugging Face Hub or downloads URLs.

Usage:
  python benchmarks/data/fetch_data.py --all --root outputs/data
  python benchmarks/data/fetch_data.py aime25 aime26 --root outputs/data
  python benchmarks/data/fetch_data.py --list                 # print every manifest entry, no network
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_manifests() -> dict[str, str]:
    """name -> path, over every benchmarks/*/datasets.json and benchmarks/*/*/datasets.json."""
    out = {}
    for path in sorted(glob.glob(os.path.join(REPO_ROOT, "benchmarks", "*", "datasets.json")) +
                        glob.glob(os.path.join(REPO_ROOT, "benchmarks", "*", "*", "datasets.json"))):
        with open(path) as f:
            spec = json.load(f)
        for name in spec:
            out[name] = path
    return out


def _load_entry(name: str) -> tuple[dict, str]:
    manifests = _find_manifests()
    if name not in manifests:
        raise KeyError(f"{name!r} is not in any benchmarks/*/datasets.json (known: {sorted(manifests)})")
    path = manifests[name]
    with open(path) as f:
        return json.load(f)[name], path


def _fetch_hf_dataset(name: str, entry: dict, root: str) -> tuple[str, str]:
    """Load a Hugging Face Hub dataset at a pinned revision and serialize it to a stable local JSONL
    file (one JSON object per line, in dataset order); returns (relative_file, sha256)."""
    import datasets

    kwargs = dict(revision=entry["revision"], split=entry.get("split", "test"))
    try:
        # If the pinned revision is already in the local HF cache, this needs no network access.
        os.environ["HF_HUB_OFFLINE"] = "1"
        ds = datasets.load_dataset(entry["repo"], **kwargs)
    except Exception:
        os.environ.pop("HF_HUB_OFFLINE", None)  # only this call may reach the Hub
        ds = datasets.load_dataset(entry["repo"], **kwargs)
    rel = entry.get("file", f"{name}.jsonl")
    out_path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rel, _sha256_file(out_path)


def _local_override(name: str) -> str | None:
    """`SEALKV_DATA_LOCAL_<NAME>` (name upper-cased, non-alnum -> `_`) lets a builder point at a file
    or directory it already has (e.g. another dataset cache on the same machine) instead of
    downloading; never set in the repository itself, only in a builder's own shell."""
    key = "SEALKV_DATA_LOCAL_" + "".join(c if c.isalnum() else "_" for c in name.upper())
    return os.environ.get(key)


def _fetch_url(name: str, entry: dict, root: str) -> tuple[str, str]:
    rel = entry.get("file", os.path.basename(entry["url"]))
    out_path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    local_copy = _local_override(name)
    if local_copy and os.path.exists(local_copy):
        print(f"[fetch_data] {name}: using local override {local_copy} (no network)", flush=True)
        shutil.copyfile(local_copy, out_path)
    else:
        urllib.request.urlretrieve(entry["url"], out_path)
    algo = entry.get("hash_algo", "sha256")
    got = _md5_file(out_path) if algo == "md5" else _sha256_file(out_path)
    want = entry.get("md5") if algo == "md5" else entry.get("sha256")
    if want and got != want:
        raise ValueError(f"{name}: downloaded file hash {got} != manifest {algo} {want} (path {out_path})")
    return rel, got if algo == "sha256" else _sha256_file(out_path)


def _fetch_nltk(name: str, entry: dict, root: str) -> tuple[str, str]:
    """Install an NLTK resource into `$NLTK_DATA` (or a `<root>/nltk_data` fallback) and copy its
    downloaded archive into `<root>` so its hash can be recorded (NLTK does not expose one itself)."""
    import nltk

    nltk_data_dir = os.environ.get("NLTK_DATA") or os.path.join(root, "nltk_data")
    os.makedirs(nltk_data_dir, exist_ok=True)
    if nltk_data_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_data_dir)
    package = entry["package"]
    local_copy = _local_override(name)
    rel = entry.get("file", f"{name}.zip")
    out_path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if local_copy and os.path.exists(local_copy):
        print(f"[fetch_data] {name}: using local override {local_copy} (no network)", flush=True)
        shutil.copyfile(local_copy, out_path)
        # also install into nltk_data_dir so nltk.data.find succeeds without a second download
        target = os.path.join(nltk_data_dir, "tokenizers", package)
        if not os.path.isdir(target):
            import zipfile

            with zipfile.ZipFile(out_path) as zf:
                zf.extractall(os.path.join(nltk_data_dir, "tokenizers"))
    else:
        nltk.download(package, download_dir=nltk_data_dir)
        found_zip = os.path.join(nltk_data_dir, "tokenizers", f"{package}.zip")
        if os.path.exists(found_zip):
            shutil.copyfile(found_zip, out_path)
        else:  # nltk already extracted it and removed the zip; hash the extracted directory listing instead
            target = os.path.join(nltk_data_dir, "tokenizers", package)
            names = sorted(os.path.relpath(os.path.join(dp, fn), target)
                           for dp, _, fns in os.walk(target) for fn in fns)
            with open(out_path, "w") as f:
                json.dump(names, f)
    return rel, _sha256_file(out_path)


_FETCHERS = {"hf-dataset": _fetch_hf_dataset, "url": _fetch_url, "nltk": _fetch_nltk}


class ForeignManifestEntry(Exception):
    """Raised for a `datasets.json` entry with no `kind` field. Such an entry belongs to another
    component's manifest (for example `benchmarks/kld/datasets.json`, which that component fetches
    itself). Under `--all` it is reported as skipped, not as a failed fetch."""


def fetch_one(name: str, root: str) -> None:
    entry, manifest_path = _load_entry(name)
    if "kind" not in entry:
        raise ForeignManifestEntry(
            f"{name}: entry in {manifest_path} has no 'kind' field, so it does not match this "
            f"script's manifest schema (expected one of {sorted(_FETCHERS)}); this is almost always "
            "another component's own, differently-shaped datasets.json, not a fetch failure"
        )
    kind = entry["kind"]
    if kind not in _FETCHERS:
        raise ValueError(f"{name}: unknown kind {kind!r} (expected one of {sorted(_FETCHERS)})")
    print(f"[fetch_data] {name}: fetching ({kind}) from {manifest_path} ...", flush=True)
    rel, digest = _FETCHERS[kind](name, entry, root)
    manifest_out = os.path.join(root, "MANIFEST.json")
    manifest = {}
    if os.path.exists(manifest_out):
        with open(manifest_out) as f:
            manifest = json.load(f)
    manifest[name] = {"file": rel, "sha256": digest, "kind": kind, "source_manifest": manifest_path}
    os.makedirs(root, exist_ok=True)
    with open(manifest_out, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f"[fetch_data] {name}: wrote {os.path.join(root, rel)} sha256={digest}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="dataset names to fetch (see --list)")
    ap.add_argument("--all", action="store_true", help="fetch every entry in every datasets.json")
    ap.add_argument("--root", default="outputs/data", help="directory to write local files and MANIFEST.json into")
    ap.add_argument("--list", action="store_true", help="print every known dataset name and its manifest, no network")
    args = ap.parse_args()

    manifests = _find_manifests()
    if args.list:
        for name in sorted(manifests):
            entry, _ = _load_entry(name)
            # An entry with no 'kind' belongs to another component's manifest; list it anyway.
            kind = entry.get("kind", "<foreign manifest schema, no 'kind'>")
            print(f"{name}: kind={kind} source={manifests[name]}")
        return 0
    names = sorted(manifests) if args.all else args.names
    if not names:
        ap.error("give dataset names, --all, or --list")
    os.makedirs(args.root, exist_ok=True)
    failures = []
    foreign = []
    for name in names:
        try:
            fetch_one(name, args.root)
        except ForeignManifestEntry as exc:
            # Not a fetch failure (see ForeignManifestEntry). With an explicit name list, re-raise.
            if not args.all:
                raise
            print(f"[fetch_data] {name}: SKIPPED (not this script's manifest schema): {exc}", flush=True)
            foreign.append(name)
        except Exception as exc:
            # Under --all, keep going past a failed entry (bad hash, network error); with explicit
            # names, re-raise.
            if not args.all:
                raise
            print(f"[fetch_data] {name}: FAILED ({exc.__class__.__name__}: {exc})", flush=True)
            failures.append(name)
    recognized = len(names) - len(foreign)
    ok = recognized - len(failures)
    msg = f"[fetch_data] done: {ok}/{recognized} dataset(s) verified into {args.root}"
    if foreign:
        msg += f"; skipped (foreign manifest schema, not counted as failures): {foreign}"
    if failures:
        msg += f"; failed: {failures}"
    print(msg)
    # The exit code counts only entries with a known `kind`; foreign-schema entries never fail the run.
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
