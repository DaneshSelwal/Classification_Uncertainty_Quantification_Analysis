#!/usr/bin/env python3
"""Upload one dataset folder of the Hugging Face staging tree, resumably, in small commits.

The Hub repository has the same layout as GitHub: examples/<suite>/README.md, examples/<suite>/report/
and examples/<suite>/results/ (here with the heavy files too: reports, logs, models).

Usage: upload_hf.py <staging_dir> <dataset_folder> ["<commit message prefix>"] [--delete PATH ...]
Needs a Hugging Face login with write access (`hf auth login`).

The folder is sent in batches (one commit per batch: executed notebooks, tables, figures, ...,
models in groups of a few files). Files already on the Hub with the same size are skipped, so an
interrupted upload continues where it stopped. The model card <staging_dir>/README.md goes with
the first batch. After uploading, every file is checked on the Hub (path and size); with --delete,
the staging folder and the given paths are removed once all files are confirmed (to save disk space).
"""
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "DaneshSelwal/Classification-Uncertainty-Quantification"
ROOT = Path(__file__).resolve().parents[2]
BATCH_MB = 400          # at most this much per commit


def remote_sizes(api: HfApi, folder: str) -> dict:
    try:
        return {e.path: e.size for e in api.list_repo_tree(REPO, path_in_repo=folder, recursive=True)
                if getattr(e, "size", None) is not None}
    except Exception:
        return {}                               # folder not on the Hub yet


def main() -> None:
    args = sys.argv[1:]
    delete = args[args.index("--delete") + 1:] if "--delete" in args else None
    args = args[:args.index("--delete")] if "--delete" in args else args
    staging, folder = Path(args[0]), args[1]
    prefix = args[2] if len(args) > 2 else f"{folder}: v2.0 results"
    root = staging / folder
    if not (root / "MANIFEST.json").exists():
        sys.exit(f"{root} has no MANIFEST.json; run organize_run.py first")
    api = HfApi()
    base = f"examples/{folder}"                 # same layout as the GitHub repository
    remote = remote_sizes(api, base)
    dest: dict[Path, str] = {p: f"{base}/results/{p.relative_to(root).as_posix()}"
                             for p in sorted(root.rglob("*")) if p.is_file()}
    page = ROOT / "examples" / folder           # dataset README and curated report figures
    for p in [page / "README.md", *sorted((page / "report").glob("*"))]:
        if p.is_file():
            dest[p] = f"{base}/{p.relative_to(page).as_posix()}"
    files = list(dest)
    todo = [p for p in files if remote.get(dest[p]) != p.stat().st_size]
    print(f"{folder}: {len(files)} files, {len(files) - len(todo)} already on the Hub, {len(todo)} to upload "
          f"({sum(p.stat().st_size for p in todo) / 1e6:.0f} MB)", flush=True)

    # group by top-level sub-folder, split groups larger than BATCH_MB
    groups: dict[str, list[list[Path]]] = {}
    for p in todo:
        parts = Path(dest[p]).relative_to(base).parts
        top = parts[1] if parts[0] == "results" and len(parts) > 2 else parts[0] if len(parts) > 1 else "files"
        batches = groups.setdefault(top, [[]])
        if batches[-1] and sum(q.stat().st_size for q in batches[-1]) + p.stat().st_size > BATCH_MB * 1e6:
            batches.append([])
        batches[-1].append(p)

    readme = staging / "README.md"
    first = True
    for top, batches in groups.items():
        for i, batch in enumerate(batches, 1):
            ops = [CommitOperationAdd(path_in_repo=dest[p], path_or_fileobj=str(p)) for p in batch]
            if first and readme.exists():
                ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme)))
            part = f" ({i}/{len(batches)})" if len(batches) > 1 else ""
            mb = sum(p.stat().st_size for p in batch) / 1e6
            print(f"  committing {top}{part}: {len(batch)} files, {mb:.0f} MB ...", flush=True)
            for attempt in range(6):        # network errors: wait and send the batch again
                try:
                    api.create_commit(repo_id=REPO, repo_type="model", operations=ops,
                                      commit_message=f"{prefix} - {top}{part}")
                    break
                except Exception as e:  # noqa: BLE001
                    wait = 60 * (attempt + 1)
                    print(f"  commit failed ({type(e).__name__}), retry {attempt + 1} in {wait} s", flush=True)
                    time.sleep(wait)
            else:
                sys.exit(f"  ! {top}{part} could not be uploaded; nothing deleted")
            first = False
    if not todo and readme.exists():
        api.upload_file(repo_id=REPO, path_or_fileobj=str(readme), path_in_repo="README.md",
                        commit_message="model card")
    remote = remote_sizes(api, base)
    missing = [p for p in files if remote.get(dest[p]) != p.stat().st_size]
    print(f"verified on the Hub: {len(files) - len(missing)}/{len(files)} files", flush=True)
    if missing:
        sys.exit(f"NOT deleting anything; {len(missing)} files missing or different, e.g. {missing[0]}")
    if delete is not None:
        for d in [root, *map(Path, delete)]:
            if d.exists():
                shutil.rmtree(d)
                print(f"  deleted local copy {d}", flush=True)
    print(f"done: https://huggingface.co/{REPO}/tree/main/{base}", flush=True)


if __name__ == "__main__":
    main()
