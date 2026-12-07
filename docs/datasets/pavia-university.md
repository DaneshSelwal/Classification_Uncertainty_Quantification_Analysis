# Pavia University

*Example implementation* · Hyperspectral (ROSIS), Pavia, Italy

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.958, Cohen's κ 0.943); the three backbones span accuracy 0.808–0.958.
* **Conformal prediction:** 0 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 0.93–1.55 classes out of 9.
* **DAPM:** the share of scene pixels flagged uncertain is 26% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 610 × 340 pixels |
| Spectral bands | 103 |
| Classes | 9 |
| Labelled pixels | 42,776 |
| Source | Grupo de Inteligencia Computacional (GIC), Universidad del País Vasco — Hyperspectral Remote Sensing Scenes |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 15874, 'val': 3655, 'cal': 5354, 'eval': 5355}` |
| Run | `CLA28_11_2026_19_40`, 12/12 stages completed, 9.3 h on Kaggle ([`sujalml/cla28-11-2026-19-40`](https://www.kaggle.com/code/sujalml/cla28-11-2026-19-40)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Meadows* has 18,649 labelled pixels and *Shadows* only 947. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/pavia-university/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Pavia University scene (610×340 pixels, 103 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 9 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## Results

The results are split into these pages:

2. [Classification with three backbones](pavia-university-classification-with-three-backbones.md)
3. [Conformal prediction](pavia-university-conformal-prediction.md)
4. [Spatially-aware conformal prediction (SACP)](pavia-university-spatially-aware-conformal-prediction-sacp.md)
5. [Multi-head conformal prediction (Multi-CP)](pavia-university-multi-head-conformal-prediction-multi-cp.md)
6. [Credal methods: CREDIT and CreDE](pavia-university-credal-methods-credit-and-crede.md)
7. [DAPM (diffusion-based classification)](pavia-university-dapm-diffusion-based-classification.md)

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/pavia_university_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
