#!/usr/bin/env python3
"""One-off: move a dataset on Hugging Face from <suite>/... to examples/<suite>/results/... (the GitHub layout)
and add the dataset's README.md and report/ figures, in one commit per dataset.

Usage: hf_relayout.py <suite> [<suite> ...]
Large (LFS) files are copied on the Hub without re-uploading. Small files are re-sent from the identical
GitHub copy in examples/<suite>/results/ (checked by git blob hash), or downloaded from the Hub when
there is no local copy. The old folder is deleted in the same commit.
"""
import hashlib
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, hf_hub_download

REPO = "DaneshSelwal/Classification-Uncertainty-Quantification"
ROOT = Path(__file__).resolve().parents[2]


def git_blob_sha(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main() -> None:
    api = HfApi()
    for suite in sys.argv[1:]:
        files = [e for e in api.list_repo_tree(REPO, path_in_repo=suite, recursive=True) if hasattr(e, "size")]
        if not files:
            print(f"{suite}: nothing under {suite}/ on the Hub, skipped")
            continue
        local = ROOT / "examples" / suite
        ops, n_copy, n_local, n_dl = [], 0, 0, 0
        for e in files:
            rel = e.path[len(suite) + 1:]
            dst = f"examples/{suite}/results/{rel}"
            if e.lfs:
                ops.append(CommitOperationCopy(src_path_in_repo=e.path, path_in_repo=dst))
                n_copy += 1
                continue
            src = local / "results" / rel
            if src.exists() and git_blob_sha(src) == e.blob_id:
                n_local += 1
            else:
                src = Path(hf_hub_download(REPO, e.path))
                n_dl += 1
            ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)))
        extra = [local / "README.md", *sorted((local / "report").glob("*"))]
        for p in extra:
            if p.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"examples/{suite}/{p.relative_to(local).as_posix()}",
                                              path_or_fileobj=str(p)))
        ops.append(CommitOperationDelete(path_in_repo=f"{suite}/", is_folder=True))
        print(f"{suite}: {n_copy} copied on the Hub, {n_local} re-sent from GitHub copy, {n_dl} downloaded, "
              f"{len(extra)} README/report files added", flush=True)
        api.create_commit(repo_id=REPO, repo_type="model", operations=ops,
                          commit_message=f"layout: {suite} moved to examples/{suite}/ (same layout as GitHub)")
        after = {e.path: e.size for e in api.list_repo_tree(REPO, path_in_repo=f"examples/{suite}/results",
                                                             recursive=True) if hasattr(e, "size")}
        missing = [e.path for e in files if after.get(f"examples/{suite}/results/{e.path[len(suite) + 1:]}") != e.size]
        print(f"  checked: {len(files) - len(missing)}/{len(files)} files at the new place", flush=True)
        if missing:
            sys.exit(f"  ! missing after move: {missing[:3]}")


if __name__ == "__main__":
    main()
