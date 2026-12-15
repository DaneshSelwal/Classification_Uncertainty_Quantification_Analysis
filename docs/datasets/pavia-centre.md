# Pavia Centre

*Example implementation* · Hyperspectral (ROSIS), Pavia, Italy

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.991, Cohen's κ 0.987); the three backbones span accuracy 0.971–0.991.
* **Conformal prediction:** 1 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 0.93–0.99 classes out of 9.
* **DAPM:** the share of scene pixels flagged uncertain is 6% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 1096 × 715 pixels |
| Spectral bands | 102 |
| Classes | 9 |
| Labelled pixels | 148,152 |
| Source | Grupo de Inteligencia Computacional (GIC), Universidad del País Vasco — Hyperspectral Remote Sensing Scenes |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 53568, 'val': 13613, 'cal': 18522, 'eval': 18520}` |
| Run | `CLA30_11_2026_13_49`, 12/12 stages completed, 39.9 h on Kaggle ([`sujalml/cla28-11-2026-19-43`](https://www.kaggle.com/code/sujalml/cla28-11-2026-19-43), [`sujalml/cla29-11-2026-08-24`](https://www.kaggle.com/code/sujalml/cla29-11-2026-08-24), [`sujalml/cla29-11-2026-11-21`](https://www.kaggle.com/code/sujalml/cla29-11-2026-11-21), [`sujalml/cla30-11-2026-04-13`](https://www.kaggle.com/code/sujalml/cla30-11-2026-04-13), [`sujalml/cla30-11-2026-13-38`](https://www.kaggle.com/code/sujalml/cla30-11-2026-13-38), [`daneshjangra/cla30-11-2026-13-49`](https://www.kaggle.com/code/daneshjangra/cla30-11-2026-13-49), [`sujalml/cla14-12-2026-15-50`](https://www.kaggle.com/code/sujalml/cla14-12-2026-15-50), [`sujalml/cla14-12-2026-12-19`](https://www.kaggle.com/code/sujalml/cla14-12-2026-12-19)) |
| Run history | Stages 1–5 were run again on 14 December 2026 with the notebooks of this repository and the same data and spatial split. Their first run (28–29 November) used the first training of the baseline models, and that Kaggle kernel was cancelled before its model files were saved, so its results could not be reproduced from published models. The baseline (stage 0) shown here is the retrained one ([`sujalml/cla29-11-2026-11-21`](https://www.kaggle.com/code/sujalml/cla29-11-2026-11-21)); stages 1–2 and 9–10 use its model files, and stage 5 the published ensemble. Two further copies of stages 3–5, run in parallel on other accounts, gave ensemble accuracies within 0.013 and credal coverages within 0.035 of the published ones. The tables of the first run remain in the [run logs on Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/pavia_uncertainty_quantification/logs). |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Water* has 65,971 labelled pixels and *Self-Blocking Bricks* only 2,685. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/pavia-centre/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Pavia Centre scene (1096×715 pixels, 102 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 9 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## Results

The results are split into these pages:

2. [Classification with three backbones](pavia-centre-classification-with-three-backbones.md)
3. [Conformal prediction](pavia-centre-conformal-prediction.md)
4. [Spatially-aware conformal prediction (SACP)](pavia-centre-spatially-aware-conformal-prediction-sacp.md)
5. [Multi-head conformal prediction (Multi-CP)](pavia-centre-multi-head-conformal-prediction-multi-cp.md)
6. [Credal methods: CREDIT and CreDE](pavia-centre-credal-methods-credit-and-crede.md)
7. [DAPM (diffusion-based classification)](pavia-centre-dapm-diffusion-based-classification.md)

## Files

> **Model weights.** All model files of the published stages are on Hugging Face: the retrained baseline under `results/models/stage00_rerun/`, the 15 ensemble members under `results/models/ensembles/` and the three CREDIT networks under `results/models/credit/models/`. The model files of the first stage-0 run were not kept.

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/pavia_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
