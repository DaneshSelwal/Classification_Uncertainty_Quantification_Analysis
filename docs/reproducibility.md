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
huggingface-cli download DaneshSelwal/Classification-Uncertainty-Quantification --include "<dataset_folder>/models/*"
```

Local checks that need no GPU: `python tools/check_notebooks.py` (static checks of all 132 notebooks) and
`python tools/dry_run_data.py examples/<dataset> <data_dir>` (data loading and split of every stage).
