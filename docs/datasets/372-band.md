# 372-Band Hyperspectral

*Example implementation* · Hyperspectral (372 bands)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.896, Cohen's κ 0.883); the three backbones span accuracy 0.501–0.896.
* **Conformal prediction:** 5 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.31–6.99 classes out of 13.
* **DAPM:** the share of scene pixels flagged uncertain is 91% (AlexNet), 63% (GFNet), 36% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 1101 × 566 pixels |
| Spectral bands | 372 |
| Classes | 13 |
| Labelled pixels | 7,849 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 2587, 'val': 730, 'cal': 1077, 'eval': 994}` |
| Run | `CLA29_11_2026_05_08`, 12/12 stages completed, 9.2 h on Kaggle ([`sujalml/cla29-11-2026-05-08`](https://www.kaggle.com/code/sujalml/cla29-11-2026-05-08)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 12* has 1,551 labelled pixels and *Class 1* only 170. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/372-band/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The 372-Band Hyperspectral scene (1101×566 pixels, 372 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 13 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## Results

The results are split into these pages:

2. [Classification with three backbones](372-band-classification-with-three-backbones.md)
3. [Conformal prediction](372-band-conformal-prediction.md)
4. [Spatially-aware conformal prediction (SACP)](372-band-spatially-aware-conformal-prediction-sacp.md)
5. [Multi-head conformal prediction (Multi-CP)](372-band-multi-head-conformal-prediction-multi-cp.md)
6. [Credal methods: CREDIT and CreDE](372-band-credal-methods-credit-and-crede.md)
7. [DAPM (diffusion-based classification)](372-band-dapm-diffusion-based-classification.md)

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/372_band_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/372_band_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
