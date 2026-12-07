# Hissar-25

*Example implementation* · Multispectral (4 bands), Hisar region

## Key results

* **Classification:** GFNet is the most accurate backbone (accuracy 0.857, Cohen's κ 0.814); the three backbones span accuracy 0.783–0.857.
* **Conformal prediction:** 2 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.55–3.72 classes out of 8.
* **DAPM:** the share of scene pixels flagged uncertain is 24% (AlexNet), 1% (GFNet), 36% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 722 × 1014 pixels |
| Spectral bands | 4 |
| Classes | 8 |
| Labelled pixels | 44,827 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 17528, 'val': 4224, 'cal': 5605, 'eval': 5624}` |
| Run | `CLA28_11_2026_19_42`, 12/12 stages completed, 11.5 h on Kaggle ([`daneshjangra/cla28-11-2026-19-42`](https://www.kaggle.com/code/daneshjangra/cla28-11-2026-19-42)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 7* has 17,064 labelled pixels and *Class 3* only 680. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/hissar-25/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Hissar-25 scene (722×1014 pixels, 4 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## Results

The results are split into these pages:

2. [Classification with three backbones](hissar-25-classification-with-three-backbones.md)
3. [Conformal prediction](hissar-25-conformal-prediction.md)
4. [Spatially-aware conformal prediction (SACP)](hissar-25-spatially-aware-conformal-prediction-sacp.md)
5. [Multi-head conformal prediction (Multi-CP)](hissar-25-multi-head-conformal-prediction-multi-cp.md)
6. [Credal methods: CREDIT and CreDE](hissar-25-credal-methods-credit-and-crede.md)
7. [DAPM (diffusion-based classification)](hissar-25-dapm-diffusion-based-classification.md)

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/hissar_25_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hissar_25_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
