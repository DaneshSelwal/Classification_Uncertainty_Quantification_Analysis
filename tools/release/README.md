# Release tools

How the results of a Kaggle run become `examples/<dataset>/results/` on GitHub and the same path, with the heavy files (reports, logs, model weights), on
[Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification).
Nothing is recomputed; files are copied byte for byte and only the executed notebooks are renamed.

| Step | Command |
|---|---|
| 1. Download the kernel output (one file type at a time) | `kaggle kernels output <owner>/<kernel> -p dl/<dataset> --file-pattern '<regex>'` |
| 2. Lay out GitHub + Hugging Face trees, extract figures, write `MANIFEST.json` | `python tools/release/organize_run.py dl/<dataset> --github-dir examples/<suite>/results --hf-dir .hf_staging/<suite>` |
| 3. Curated report figures (numbered; maps recovered pixel-exactly from the run's map images and redrawn side by side, charts drawn from the tables) | `python tools/release/make_figures.py <suite>` |
| 4. Dataset README and web page (numbered sections, tables and figures), overview table | `python tools/release/build_pages.py` |
| 5. Upload to Hugging Face (resumable) | `python tools/release/upload_hf.py .hf_staging <suite>` (batched commits; re-running skips files already uploaded) |
| 6. Check manifests (also run in CI) | `python tools/release/verify_manifests.py` |

`datasets.json` holds the facts per dataset (scene size, bands, classes, labelled pixels — read from the runs —
the final run name and the Kaggle kernels it consists of). `copy_site_figures.py` runs in the website workflow
and copies `examples/<suite>/report/*.png` into the site.

Executed notebook names:

| Kaggle output | Published as |
|---|---|
| `EXECUTED_00_model_training.ipynb` | `00_baseline_training.ipynb` |
| `EXECUTED_01_model_uncertainty_comparison.ipynb` | `01_conformal_prediction.ipynb` |
| `EXECUTED_02_model_sacp_comparison.ipynb` | `02_sacp_spatial_conformal.ipynb` |
| `EXECUTED_03_model_training_ensembles.ipynb` | `03_deep_ensemble_training.ipynb` |
| `EXECUTED_04_model_training_credit.ipynb` | `04_credit_training.ipynb` |
| `EXECUTED_05_model_uncertainty_credal_ensemble.ipynb` | `05_crede_credal_ensemble.ipynb` |
| `EXECUTED_06_model_training_multihead.ipynb` | `06_multihead_training.ipynb` |
| `EXECUTED_07_model_uncertainty_multicp.ipynb` | `07_multi_cp.ipynb` |
| `EXECUTED_08_model_training_dapm_full.ipynb` | `08_dapm_training.ipynb` |
| `EXECUTED_09_model_uncertainty_dapm_full.ipynb` | `09_dapm_uncertainty.ipynb` |
| `EXECUTED_10_Model_uncertainty_dapm_cp.ipynb` | `10_dapm_conformal.ipynb` |
| `EXECUTED_11_Model_uncertainty_multicp_sacp.ipynb` | `11_spatial_multi_cp.ipynb` |
