"""Download the model weights used by SealKV's experiments into the Hugging Face cache, at pinned revisions.

Every model is fetched at a pinned snapshot revision (commit hash), so a new download gets the same files
the experiments used. The files land in the standard hub cache layout under HF_HOME (default
~/.cache/huggingface/), where vLLM and transformers find them with HF_HUB_OFFLINE=1.
Qwen/Qwen3-0.6B is used only for quick smoke tests.

Examples:
  python scripts/fetch_models.py --list
  python scripts/fetch_models.py --models qwen3-0.6b qwen3-8b
  python scripts/fetch_models.py --models gpt-oss-20b --dry-run
  python scripts/fetch_models.py --all --verify-only
"""
from __future__ import annotations

import argparse
import os
import sys

# name -> (hub repo id, pinned revision, default ignore patterns, used for)
MODELS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", [],
                   "smoke tests only"),
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", [],
                 "accuracy experiments (4B)"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", [],
                 "main accuracy and efficiency experiments; KL divergence"),
    "qwen3-14b": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18", [],
                  "accuracy experiments (14B)"),
    "qwen3-32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", [],
                  "tau2-bench user simulator"),
    "qwen3-coder-30b-a3b": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120", [],
                            "agentic benchmarks (SWE-bench Verified, tau2-bench)"),
    "gpt-oss-20b": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee", ["original/*", "metal/*"],
                    "reasoning accuracy (20B)"),
    "gpt-oss-120b": ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a", ["original/*", "metal/*"],
                     "reasoning accuracy (120B)"),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Model names: " + ", ".join(MODELS) + ". Revisions are listed by --list.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", metavar="NAME", default=[],
                   help="models to fetch, by short name (see --list) or hub id (default: none)")
    p.add_argument("--all", action="store_true", help="fetch every model in the table")
    p.add_argument("--list", action="store_true", help="print the table of models and pinned revisions, then exit")
    p.add_argument("--include", nargs="+", metavar="GLOB", default=None,
                   help="download only files matching these glob patterns (default: all files)")
    p.add_argument("--exclude", nargs="+", metavar="GLOB", default=None,
                   help="skip files matching these glob patterns (default: 'original/*' and 'metal/*' for the "
                        "GPT-OSS models, which vLLM does not read; nothing for the others)")
    p.add_argument("--hf-home", metavar="DIR", default=None,
                   help="Hugging Face cache root to write into (default: $HF_HOME, else ~/.cache/huggingface)")
    p.add_argument("--verify-only", action="store_true",
                   help="download nothing; check that each pinned snapshot is present in the cache")
    p.add_argument("--dry-run", action="store_true", help="print what would be downloaded, then exit")
    p.add_argument("--max-workers", type=int, default=8, metavar="N",
                   help="parallel file downloads (default: 8)")
    return p.parse_args(argv)


def resolve(names):
    out = []
    by_repo = {v[0].lower(): k for k, v in MODELS.items()}
    for n in names:
        key = n.lower()
        if key in MODELS:
            out.append(key)
        elif key in by_repo:
            out.append(by_repo[key])
        else:
            sys.exit(f"fetch_models.py: unknown model {n!r}; known: {', '.join(MODELS)}")
    return list(dict.fromkeys(out))


def main(argv=None):
    a = parse_args(argv)
    if a.list:
        for k, (repo, rev, ign, use) in MODELS.items():
            print(f"{k:22s} {repo:36s} {rev}  {use}" + (f"  (skips {', '.join(ign)})" if ign else ""))
        return 0
    names = list(MODELS) if a.all else resolve(a.models)
    if not names:
        print("fetch_models.py: nothing to do; pass --models NAME ... or --all (see --list)", file=sys.stderr)
        return 2
    if a.hf_home:
        os.environ["HF_HOME"] = os.path.abspath(a.hf_home)
    if a.dry_run:
        for k in names:
            repo, rev, ign, _ = MODELS[k]
            excl = a.exclude if a.exclude is not None else ign
            print(f"would fetch {repo}@{rev} include={a.include or ['*']} exclude={excl or []} "
                  f"into HF_HOME={os.environ.get('HF_HOME', '~/.cache/huggingface')}")
        return 0
    if not a.verify_only:
        # downloads need the hub, even if the shell exports HF_HUB_OFFLINE=1
        os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download  # imported here so that --help and --list work without it

    bad = 0
    for k in names:
        repo, rev, ign, _ = MODELS[k]
        excl = a.exclude if a.exclude is not None else ign
        try:
            path = snapshot_download(repo_id=repo, revision=rev, allow_patterns=a.include, ignore_patterns=excl or None,
                                     local_files_only=a.verify_only, max_workers=a.max_workers)
        except Exception as exc:  # report every model, then fail
            bad += 1
            what = "not in the cache" if a.verify_only else "download failed"
            print(f"[fetch_models] {repo}@{rev}: {what}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
            continue
        if os.path.basename(os.path.normpath(path)) != rev:
            bad += 1
            print(f"[fetch_models] {repo}: snapshot path {path} does not end in the pinned revision", file=sys.stderr)
            continue
        print(f"[fetch_models] {repo}@{rev}: {'present' if a.verify_only else 'ok'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
