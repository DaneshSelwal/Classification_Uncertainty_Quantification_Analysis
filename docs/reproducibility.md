# Reproducibility

## How the results were produced

* Every dataset ran the 12 v2.0 notebooks in order inside Kaggle kernels (GPU, or CPU where the GPU quota was
  used up). A small runner (`tools/kaggle/make_suite_kernel.py`) copies the notebooks into the kernel and executes
  them with papermill; each executed notebook is saved with all its outputs (`EXECUTED_NN_*.ipynb`).
* Large scenes did not fit into Kaggle's 12-hour limit, so their stages were split over **chained kernels**: a later
  kernel mounts the output of the kernel that ran stage 00 and reuses exactly those trained models. The split is
  deterministic (fixed seed, computed from the label map) and each notebook re-verifies it.
* Every kernel, its push time and outcome are listed in `provenance/run_registry.tsv`; the final run per dataset is
  in `provenance/run_plan.tsv`. Short "smoke" runs that preceded the full runs are in `provenance/smoke_runs/`.

## Run-to-run variation

Every number on this site comes from **one** training run per dataset; there are no repeated seeds or error bars.
For Pavia Centre, stages 3–5 were run three times independently on the same data, split and baseline models
(December 2026), which shows how much the results move between runs:

| Result (Pavia Centre) | Run 1 (published) | Run 2 | Run 3 | Spread |
|---|---|---|---|---|
| CREDIT coverage, AlexNet | 0.908 | 0.935 | 0.943 | 0.035 |
| CREDIT coverage, GFNet | 0.924 | 0.930 | 0.936 | 0.012 |
| CREDIT coverage, ViT | 0.916 | 0.911 | 0.927 | 0.016 |
| CreDE coverage, AlexNet | 0.950 | 0.959 | 0.961 | 0.011 |
| Ensemble mean accuracy, AlexNet | 0.918 | 0.922 | 0.909 | 0.013 |
| Ensemble mean accuracy, GFNet / ViT | 0.990 / 0.989 | 0.990 / 0.989 | 0.990 / 0.989 | < 0.001 |

Differences between methods or backbones smaller than about 0.01–0.03, especially for the weaker AlexNet backbone and
for CREDIT, should therefore not be read as real. The conformal coverages are less sensitive to this: given fixed
models, their sampling error is about $\sqrt{0.95 \times 0.05 / n}$ for $n$ evaluation pixels (0.002 for Pavia
Centre's 18,520 pixels, 0.001 for Hisar-3's 62,188).

## How the results were published

1. The output files of each final kernel were downloaded with the Kaggle CLI (`kaggle kernels output`).
2. `tools/release/organize_run.py` copied them **byte for byte** into a fixed layout, only renaming the executed
   notebooks (`EXECUTED_00_model_training.ipynb` → `00_baseline_training.ipynb`), and wrote `MANIFEST.json`
   with the SHA-256 of every file.
3. `tools/release/extract_figures.py` wrote out the images embedded in the executed notebooks and Excel reports.
4. `tools/release/build_pages.py` generated each dataset's README and web page from the result tables.

Light files (executed notebooks, tables, figures) are in this GitHub repository; model weights, Excel reports,
large per-pixel tables and the Kaggle logs are on
[Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification). Both copies share
the same `MANIFEST.json`, so any file can be checked:

```bash
sha256sum examples/indian_pines_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb
# compare with the entry in examples/indian_pines_uncertainty_quantification/results/MANIFEST.json
```

## Running it yourself

```bash
pip install -r requirements.txt
# 1. get the data: the Kaggle dataset linked on the dataset's page, placed in examples/<dataset>/data/
# 2. run the 12 notebooks in stage order (see Pipeline & methods), or on Kaggle:
python tools/kaggle/make_suite_kernel.py examples/<dataset> <job_dir> <kaggle_dataset>
# 3. or skip training: download the trained models from Hugging Face
hf download DaneshSelwal/Classification-Uncertainty-Quantification --include "examples/<dataset>/results/models/*" --local-dir hf
```

Local checks that need no GPU: `python tools/check_notebooks.py` (static checks of all 132 notebooks) and
`python tools/dry_run_data.py examples/<dataset> <data_dir>` (data loading and split of every stage).
