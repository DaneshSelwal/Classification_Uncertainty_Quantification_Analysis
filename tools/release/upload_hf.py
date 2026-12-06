#!/usr/bin/env python3
"""Upload one dataset folder of the Hugging Face staging tree, resumably, in small commits.

Usage: upload_hf.py <staging_dir> <dataset_folder> ["<commit message prefix>"]
Needs a Hugging Face login with write access (`hf auth login`).

The folder is sent in batches (one commit per batch: executed notebooks, tables, figures, ...,
models in groups of a few files). Files already on the Hub with the same size are skipped, so an
interrupted upload continues where it stopped. The model card <staging_dir>/README.md goes with
the first batch.
"""
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "DaneshSelwal/Classification-Uncertainty-Quantification"
BATCH_MB = 400          # at most this much per commit


def main() -> None:
    staging, folder = Path(sys.argv[1]), sys.argv[2]
    prefix = sys.argv[3] if len(sys.argv) > 3 else f"{folder}: v2.0 results"
    root = staging / folder
    if not (root / "MANIFEST.json").exists():
        sys.exit(f"{root} has no MANIFEST.json; run organize_run.py first")
    api = HfApi()
    remote = {}
    try:
        for e in api.list_repo_tree(REPO, path_in_repo=folder, recursive=True):
            if getattr(e, "size", None) is not None:
                remote[e.path] = e.size
    except Exception:
        pass                                    # folder not on the Hub yet

    files = sorted(p for p in root.rglob("*") if p.is_file())
    todo = [p for p in files if remote.get(p.relative_to(staging).as_posix()) != p.stat().st_size]
    print(f"{folder}: {len(files)} files, {len(files) - len(todo)} already on the Hub, {len(todo)} to upload "
          f"({sum(p.stat().st_size for p in todo) / 1e6:.0f} MB)", flush=True)

    # group by top-level sub-folder, split groups larger than BATCH_MB
    groups: dict[str, list[list[Path]]] = {}
    for p in todo:
        top = p.relative_to(root).parts[0] if len(p.relative_to(root).parts) > 1 else "files"
        batches = groups.setdefault(top, [[]])
        if batches[-1] and sum(q.stat().st_size for q in batches[-1]) + p.stat().st_size > BATCH_MB * 1e6:
            batches.append([])
        batches[-1].append(p)

    readme = staging / "README.md"
    first = True
    for top, batches in groups.items():
        for i, batch in enumerate(batches, 1):
            ops = [CommitOperationAdd(path_in_repo=p.relative_to(staging).as_posix(), path_or_fileobj=str(p))
                   for p in batch]
            if first and readme.exists():
                ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme)))
            part = f" ({i}/{len(batches)})" if len(batches) > 1 else ""
            mb = sum(p.stat().st_size for p in batch) / 1e6
            print(f"  committing {top}{part}: {len(batch)} files, {mb:.0f} MB ...", flush=True)
            api.create_commit(repo_id=REPO, repo_type="model", operations=ops,
                              commit_message=f"{prefix} - {top}{part}")
            first = False
    if not todo and readme.exists():
        api.upload_file(repo_id=REPO, path_or_fileobj=str(readme), path_in_repo="README.md",
                        commit_message="model card")
    print(f"done: https://huggingface.co/{REPO}/tree/main/{folder}", flush=True)


if __name__ == "__main__":
    main()
