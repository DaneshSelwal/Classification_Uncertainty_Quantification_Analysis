#!/usr/bin/env python3
"""Refresh the light files on Hugging Face after the pages are rebuilt:

* the model repository: examples/<suite>/README.md and examples/<suite>/report/ of every published dataset
* the Space: a fresh static build of the MkDocs website

Usage: sync_hf_pages.py [--site-dir DIR]   (run after build_pages.py; needs `mkdocs` and a Hugging Face login)
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "DaneshSelwal/Classification-Uncertainty-Quantification"
ROOT = Path(__file__).resolve().parents[2]
SPACE_CARD = """---
title: Classification Uncertainty Quantification
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: static
pinned: true
license: apache-2.0
short_description: Uncertainty quantification for land-cover classification
---

Results website of **Classification Uncertainty Quantification (v2.0)**: conformal prediction (split, RAPS,
class-conditional, clustered, RC3P, SACP, Multi-CP), credal methods (CREDIT, CreDE) and diffusion-based DAPM
on 11 remote-sensing datasets, with numbered figures and tables per dataset.

* Code and executed notebooks: [GitHub](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis)
* Model weights, Excel reports and logs: [model repository](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification) (same folder layout as GitHub)

This Space is a static copy of the [project website](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/).
"""


def main() -> None:
    api = HfApi()
    ops = []
    for page in sorted((ROOT / "examples").glob("*/README.md")):
        suite = page.parent
        if not (suite / "results" / "MANIFEST.json").exists():
            continue                                    # not published yet
        for p in [page, *sorted((suite / "report").glob("*"))]:
            if p.is_file():
                ops.append(CommitOperationAdd(path_in_repo=f"examples/{suite.name}/{p.relative_to(suite).as_posix()}",
                                              path_or_fileobj=str(p)))
    api.create_commit(repo_id=REPO, repo_type="model", operations=ops,
                      commit_message="dataset pages and report figures (rebuilt)")
    print(f"model repo: {len(ops)} page/report files refreshed", flush=True)

    site = Path(sys.argv[sys.argv.index("--site-dir") + 1]) if "--site-dir" in sys.argv else Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, str(ROOT / "tools/release/copy_site_figures.py")], check=True, cwd=ROOT)
    if site.exists():
        shutil.rmtree(site)
    subprocess.run([str(Path(sys.executable).with_name("mkdocs")), "build", "-q", "-d", str(site)], check=True, cwd=ROOT)
    (site / "README.md").write_text(SPACE_CARD)
    api.upload_folder(repo_id=REPO, repo_type="space", folder_path=str(site),
                      commit_message="results website (static build of the MkDocs site)")
    print(f"space: https://huggingface.co/spaces/{REPO}", flush=True)


if __name__ == "__main__":
    main()
