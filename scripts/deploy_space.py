"""Publish the API to a Hugging Face Docker Space as one commit.

Uploads only what the Dockerfile copies and removes everything else from the Space.
Log in first: python -c "from huggingface_hub import login; login()"

python -m scripts.deploy_space --dry-run
python -m scripts.deploy_space
"""

import argparse
import subprocess

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

FILES = [
    ".dockerignore",
    "Dockerfile",
    "requirements.txt",
    "api",
    "reranker",
    "scripts/__init__.py",
    "scripts/fetch_models.py",
    "models/ranker_v2.lgb",
    "models/corpus_stats.parquet",
    "models/evaluation.json",
    "data/demo",
    "data/raw/esci/products.parquet",
]
# Hugging Face reads its settings from this block, so it has to stay at the top.
README = """---
title: Search Re-Ranker
emoji: 🔍
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
---

# Search Re-Ranker API

The ranking server behind https://search-reranker.vercel.app. Interactive docs are at `/docs`.

Source, results and limitations: https://github.com/AthulRm18/search-reranker
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default="Atl5/ReRank")
    parser.add_argument("--dry-run", action="store_true", help="list the changes without publishing")
    args = parser.parse_args()

    listed = subprocess.run(["git", "ls-files", "--", *FILES], capture_output=True, text=True, check=True)
    paths = listed.stdout.splitlines()
    for path in paths:
        with open(path, "rb") as f:
            if f.read(40).startswith(b"version https://git-lfs"):
                raise SystemExit(f"{path} is a Git LFS placeholder. Run: git lfs pull")

    api = HfApi()
    keep = {*paths, "README.md", ".gitattributes"}
    stale = [p for p in api.list_repo_files(args.space, repo_type="space") if p not in keep]
    print("Upload:", *paths, "README.md", sep="\n  ")
    print("Remove:", *stale, sep="\n  ")
    if args.dry_run:
        return
    operations = [CommitOperationAdd(p, p) for p in paths]
    operations.append(CommitOperationAdd("README.md", README.encode()))
    operations += [CommitOperationDelete(p) for p in stale]
    commit = api.create_commit(args.space, operations, commit_message="Deploy ranker v2 API", repo_type="space")
    print("Published:", commit.commit_url)


if __name__ == "__main__":
    main()
