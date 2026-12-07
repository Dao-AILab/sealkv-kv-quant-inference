#!/usr/bin/env python3
"""Download and hash-verify the WikiText-2-raw test split that the KLD harness reads.

The pin comes from ``benchmarks/kld/datasets.json``. The source is a zip on the Hugging Face Hub,
pinned to a repository commit. The zip and the extracted file are both hash-checked.
``run_kld.py`` and the harness never download anything themselves; this script does.

Usage:
  python benchmarks/kld/fetch_wikitext2.py                       # writes under ~/.cache/sealkv/data
  python benchmarks/kld/fetch_wikitext2.py --root /path/to/data  # or $SEALKV_DATA_ROOT
  python benchmarks/kld/fetch_wikitext2.py --verify-only         # re-check hashes of an existing copy, no network

The extracted file lands at ``<root>/wikitext2/wiki.test.raw`` (``datasets.json``'s
``extract_to``), which is where ``run_kld.py`` looks for it by default (see its
``--wikitext`` help).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS_JSON = os.path.join(HERE, "datasets.json")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_entry() -> dict:
    with open(DATASETS_JSON) as f:
        spec = json.load(f)
    return spec["wikitext2"]


def _default_root() -> str:
    return os.environ.get("SEALKV_DATA_ROOT") or os.path.expanduser("~/.cache/sealkv/data")


def _local_override() -> str | None:
    """If ``SEALKV_DATA_LOCAL_WIKITEXT2`` names an existing zip, use it and skip the download."""
    return os.environ.get("SEALKV_DATA_LOCAL_WIKITEXT2")


def verify_only(root: str, entry: dict) -> int:
    out_path = os.path.join(root, entry["extract_to"])
    if not os.path.isfile(out_path):
        print(f"fetch_wikitext2.py: {out_path} does not exist; run without --verify-only first")
        return 1
    got = _sha256_file(out_path)
    want = entry["file_sha256"]
    if got != want:
        print(f"fetch_wikitext2.py: FAILED file hash: {out_path} sha256={got} != pinned {want}")
        return 1
    print(f"fetch_wikitext2.py: OK {out_path} sha256={got} ({os.path.getsize(out_path)} bytes)")
    return 0


def fetch(root: str, entry: dict, force: bool) -> int:
    out_path = os.path.join(root, entry["extract_to"])
    if os.path.isfile(out_path) and not force:
        got = _sha256_file(out_path)
        if got == entry["file_sha256"]:
            print(f"fetch_wikitext2.py: {out_path} already present and verified (sha256={got}); "
                 f"pass --force to re-download")
            return 0
        print(f"fetch_wikitext2.py: {out_path} exists but sha256={got} != pinned "
             f"{entry['file_sha256']}; re-fetching")

    url = entry["url"].format(commit=entry["commit"])
    local_zip = _local_override()
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = os.path.join(tmp, "wikitext-2-raw-v1.zip")
        if local_zip and os.path.isfile(local_zip):
            print(f"fetch_wikitext2.py: using local override {local_zip} (no network)")
            shutil.copyfile(local_zip, zip_path)
        else:
            print(f"fetch_wikitext2.py: downloading {url}")
            urllib.request.urlretrieve(url, zip_path)

        zip_got = _sha256_file(zip_path)
        zip_want = entry["zip_sha256"]
        if zip_got != zip_want:
            print(f"fetch_wikitext2.py: FAILED zip hash: {zip_path} sha256={zip_got} != pinned {zip_want}")
            return 1
        print(f"fetch_wikitext2.py: zip verified, sha256={zip_got}")

        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(entry["archive_member"]) as member:
                data = member.read()
        file_got = _sha256_bytes(data)
        file_want = entry["file_sha256"]
        if file_got != file_want:
            print(f"fetch_wikitext2.py: FAILED extracted-file hash: {entry['archive_member']} "
                 f"sha256={file_got} != pinned {file_want}")
            return 1
        if entry.get("file_bytes") is not None and len(data) != entry["file_bytes"]:
            print(f"fetch_wikitext2.py: FAILED extracted-file size: {len(data)} != pinned "
                 f"{entry['file_bytes']} bytes")
            return 1

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(data)

    print(f"fetch_wikitext2.py: wrote {out_path} sha256={file_got} ({len(data)} bytes)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.rsplit("\n\n", 1)[-1])
    ap.add_argument("--root", default=None, metavar="DIR",
                   help="where to write wikitext2/wiki.test.raw (default: $SEALKV_DATA_ROOT "
                        "or ~/.cache/sealkv/data)")
    ap.add_argument("--force", action="store_true", help="re-download even if a verified copy exists")
    ap.add_argument("--verify-only", action="store_true",
                   help="check the hash of an existing copy; no network access")
    a = ap.parse_args(argv)

    entry = _load_entry()
    root = a.root or _default_root()
    if a.verify_only:
        return verify_only(root, entry)
    return fetch(root, entry, a.force)


if __name__ == "__main__":
    raise SystemExit(main())
