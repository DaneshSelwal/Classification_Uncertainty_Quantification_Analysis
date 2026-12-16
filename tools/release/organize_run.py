#!/usr/bin/env python3
"""Turn the raw output of one Kaggle pipeline run into the published layout.

Input : a local mirror of a Kaggle kernel's output (``kaggle kernels output``), i.e. the
        ``/kaggle/working`` folder of the run (``output/EXECUTED_*.ipynb``, ``results/``,
        ``models/`` ...). Several mirrors can be given for a run that was split over
        chained kernels; later mirrors only fill in files that earlier ones lack.
Output: two trees that share one MANIFEST (SHA-256 of every file):

  <github_dir>/                      (light, goes to GitHub: examples/<dataset>/results)
      executed_notebooks/NN_<stage>.ipynb
      tables/*.csv                    (files <= --max-mb)
      figures/*.png
      run_status.json
      MANIFEST.json
  <hf_dir>/                          (complete, goes to Hugging Face: examples/<dataset>/results)
      executed_notebooks/  tables/  figures/  run_status.json  MANIFEST.json   (same as above)
      models/...                      (.keras / .h5 / .npz weights and artefacts)
      reports/...                     (.xlsx workbooks, large CSVs)
      kaggle_logs/<kernel>.log

Nothing is recomputed: files are copied byte for byte, only renamed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

STAGES = {
    0: ("baseline/model_training.ipynb", "00_baseline_training"),
    1: ("baseline/model_uncertainty_comparison.ipynb", "01_conformal_prediction"),
    2: ("sacp/model_sacp_comparison.ipynb", "02_sacp_spatial_conformal"),
    3: ("ensemble/model_training_ensembles.ipynb", "03_deep_ensemble_training"),
    4: ("credit/model_training_credit.ipynb", "04_credit_training"),
    5: ("ensemble/model_uncertainty_credal_ensemble.ipynb", "05_crede_credal_ensemble"),
    6: ("multi_cp/model_training_multihead.ipynb", "06_multihead_training"),
    7: ("multi_cp/model_uncertainty_multicp.ipynb", "07_multi_cp"),
    8: ("dapm/model_training_dapm_full.ipynb", "08_dapm_training"),
    9: ("dapm/model_uncertainty_dapm_full.ipynb", "09_dapm_uncertainty"),
    10: ("dapm/Model_uncertainty_dapm_cp.ipynb", "10_dapm_conformal"),
    11: ("multicp_sacp/Model_uncertainty_multicp_sacp.ipynb", "11_spatial_multi_cp"),
}
WEIGHT_EXT = {".keras", ".h5", ".npz", ".npy"}
# folders that belong to tooling cloned at run time (e.g. the pinned Multi-CP repo), not results
SKIP_PARTS = {".git", "__pycache__", ".idea", "Multi-CP", "multi_cp_repo", "tmp_suite", ".virtual_documents"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_of(name: str) -> int | None:
    if name.startswith("EXECUTED_") and name[9:11].isdigit():
        return int(name[9:11])
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mirrors", nargs="+", type=Path, help="Kaggle output mirror(s), first = primary")
    ap.add_argument("--github-dir", type=Path, required=True)
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--max-mb", type=float, default=20.0, help="largest table/figure kept on GitHub")
    a = ap.parse_args()

    gh, hf = a.github_dir, a.hf_dir
    for d in (gh, hf):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    placed: dict[str, Path] = {}          # relative destination -> source
    seen_hash: dict[str, str] = {}        # (kind, sha) -> destination, de-duplicates copies of one file

    def put(src: Path, rel: str, github: bool) -> None:
        if rel in placed:
            return
        h = sha256(src)
        key = f"{Path(rel).parts[0]}:{h}"
        if key in seen_hash:                # byte-identical copy (the run saved it twice) already placed
            return
        seen_hash[key] = rel
        placed[rel] = src
        for root, on in ((hf, True), (gh, github)):
            if on:
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    status = None
    for m in a.mirrors:
        for src in sorted(m.rglob("*")):
            if not src.is_file() or SKIP_PARTS & set(src.relative_to(m).parts):
                continue
            if src.suffix == ".kaggle-partial" or src.with_name(src.name + ".kaggle-partial").exists():
                continue                    # download still in progress
            if src.name.endswith(".keras") and src.stat().st_size == 0:
                continue
            rel_src = src.relative_to(m)
            name, ext = src.name, src.suffix.lower()
            mb = src.stat().st_size / 1e6
            if ext == ".ipynb":
                st = stage_of(name)
                if st is not None:          # GitHub refuses files over 100 MB: such notebooks stay on Hugging Face only
                    put(src, f"executed_notebooks/{STAGES[st][1]}.ipynb", github=mb <= 95)
                    if mb > 95:
                        print(f"  {name}: {mb:.0f} MB, too large for GitHub, Hugging Face only")
                continue
            if name == "stage_status.json":
                if status is None:
                    status = json.loads(src.read_text())
                continue
            if ext == ".log":
                put(src, f"kaggle_logs/{name}", github=False)
            elif ext in WEIGHT_EXT:
                rel_w = rel_src.relative_to("models") if rel_src.parts[0] == "models" else rel_src
                put(src, f"models/{rel_w.as_posix()}", github=False)
            elif ext == ".xlsx":
                put(src, f"reports/{rel_src.as_posix()}", github=False)
            elif ext == ".csv":
                big = mb > a.max_mb
                put(src, f"{'reports' if big else 'tables'}/{rel_src.as_posix()}", github=not big)
            elif ext == ".json":
                put(src, f"tables/{rel_src.as_posix()}", github=True)
            elif ext == ".png":
                put(src, f"figures/{rel_src.as_posix()}", github=mb <= a.max_mb)

    if status is not None:
        for root in (gh, hf):
            (root / "run_status.json").write_text(json.dumps(status, indent=1))

    # images embedded in executed notebooks and Excel reports -> figures/notebooks, figures/reports
    sys.path.insert(0, str(Path(__file__).parent))
    from extract_figures import from_notebook, from_workbook
    for nb in sorted((hf / "executed_notebooks").glob("*.ipynb")):
        from_notebook(nb, hf / "figures" / "notebooks")
    # older runs kept the Multi-CP summary only in multicp_results.xlsx (sheet "Summary"): save that
    # sheet as a CSV next to the other tables, cell values unchanged, so the pages can read it
    if not any(r.endswith("multicp_summary_metrics.csv") for r in placed):
        for wb in sorted((hf / "reports").rglob("multicp_results.xlsx")) if (hf / "reports").exists() else []:
            import csv as _csv
            import openpyxl
            book = openpyxl.load_workbook(wb, read_only=True, data_only=True)
            if "Summary" not in book.sheetnames:
                continue
            rel = f"tables/{wb.relative_to(hf / 'reports').parent.as_posix()}/multicp_results_Summary.csv"
            for root in (hf, gh):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                with (root / rel).open("w", newline="") as f:
                    w = _csv.writer(f)
                    for row in book["Summary"].iter_rows(values_only=True):
                        if any(v is not None for v in row):
                            w.writerow(["" if v is None else v for v in row])
            placed[rel] = hf / rel
            print(f"  {rel}: Summary sheet of {wb.name} saved as CSV")
    for wb in sorted((hf / "reports").rglob("*.xlsx")) if (hf / "reports").exists() else []:
        try:
            from_workbook(wb, hf / "figures" / "reports")
        except Exception as e:  # a damaged workbook must not stop the release
            print(f"  could not read images from {wb.name}: {e}")
    extracted = [p for sub in ("notebooks", "reports") if (hf / "figures" / sub).exists()
                 for p in (hf / "figures" / sub).rglob("*") if p.is_file()]
    on_github = {sha256(gh / r) for r in placed if r.startswith("figures/") and (gh / r).exists()}
    for img in sorted(extracted):
        rel = img.relative_to(hf).as_posix()
        if rel in placed:
            continue
        placed[rel] = img
        h = sha256(img)
        if h in on_github:          # byte-identical to a figure already on GitHub: Hugging Face only
            continue
        on_github.add(h)
        if img.stat().st_size / 1e6 <= a.max_mb:
            (gh / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, gh / rel)

    manifest = {
        "note": "SHA-256 of every result file of this run. 'github' files are in the GitHub repo, "
                "all files are on Hugging Face.",
        "files": [
            {"path": rel, "sha256": sha256(hf / rel), "bytes": (hf / rel).stat().st_size,
             "github": (gh / rel).exists()}
            for rel in sorted(placed)
        ],
    }
    for root in (gh, hf):
        (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    n_gh = sum(f["github"] for f in manifest["files"])
    print(f"placed {len(placed)} files ({n_gh} on GitHub), "
          f"{sum(f['bytes'] for f in manifest['files']) / 1e6:.1f} MB total")


if __name__ == "__main__":
    main()
