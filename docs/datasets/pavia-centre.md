# Pavia Centre

*Example implementation* · Hyperspectral (ROSIS), Pavia, Italy

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.990, Cohen's κ 0.986); the three backbones span accuracy 0.972–0.990.
* **Conformal prediction:** 2 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 0.93–0.99 classes out of 9.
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
| Run | `CLA30_11_2026_13_49`, 12/12 stages completed, 40.3 h on Kaggle ([`sujalml/cla28-11-2026-19-43`](https://www.kaggle.com/code/sujalml/cla28-11-2026-19-43), [`sujalml/cla29-11-2026-08-24`](https://www.kaggle.com/code/sujalml/cla29-11-2026-08-24), [`sujalml/cla29-11-2026-11-21`](https://www.kaggle.com/code/sujalml/cla29-11-2026-11-21), [`sujalml/cla30-11-2026-04-13`](https://www.kaggle.com/code/sujalml/cla30-11-2026-04-13), [`sujalml/cla30-11-2026-13-38`](https://www.kaggle.com/code/sujalml/cla30-11-2026-13-38), [`daneshjangra/cla30-11-2026-13-49`](https://www.kaggle.com/code/daneshjangra/cla30-11-2026-13-49)) |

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

> **Model weights.** The model files of the first stage-0 run, and of stages 1–5 (ensembles, CREDIT) that ran in the same kernel, are not available: that Kaggle kernel was later cancelled and Kaggle no longer holds its output. The published baseline weights are those of the retrained stage-0 run that stages 9–10 used, under `results/models/stage00_rerun/` on Hugging Face.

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
