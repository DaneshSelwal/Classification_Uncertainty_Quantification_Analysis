#!/usr/bin/env python3
"""Upload one dataset folder of the Hugging Face staging tree as a single commit.

Usage: upload_hf.py <staging_dir> <dataset_folder> "<commit message>"
Needs a Hugging Face login with write access (`huggingface-cli login`).
The repository README (model card) at <staging_dir>/README.md is uploaded in the same commit.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "DaneshSelwal/Classification-Uncertainty-Quantification"


def main() -> None:
    staging, folder, message = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if not (staging / folder / "MANIFEST.json").exists():
        sys.exit(f"{staging / folder} has no MANIFEST.json; run organize_run.py first")
    api = HfApi()
    info = api.upload_folder(
        repo_id=REPO,
        repo_type="model",
        folder_path=str(staging),
        allow_patterns=[f"{folder}/**", "README.md"],
        commit_message=message,
    )
    print(info.commit_url if hasattr(info, "commit_url") else info)


if __name__ == "__main__":
    main()
