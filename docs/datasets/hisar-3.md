# Hisar-3

*Main study* · Multispectral (4 bands), Hisar, Haryana, India

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.904, Cohen's κ 0.876); the three backbones span accuracy 0.782–0.904.
* **Conformal prediction:** 14 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.16–2.62 classes out of 8.
* **DAPM:** the share of scene pixels flagged uncertain is 26% (AlexNet), 1% (GFNet), 1% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 1733 × 2647 pixels |
| Spectral bands | 4 |
| Classes | 8 |
| Labelled pixels | 497,400 |
| Run | `CLA06_12_2026_07_16`, 12/12 stages completed, 33.9 h on Kaggle ([`daneshselwal/cla05-12-2026-10-36`](https://www.kaggle.com/code/daneshselwal/cla05-12-2026-10-36), [`daneshselwal/cla06-12-2026-01-45`](https://www.kaggle.com/code/daneshselwal/cla06-12-2026-01-45), [`sujalml/cla05-12-2026-10-38`](https://www.kaggle.com/code/sujalml/cla05-12-2026-10-38), [`sujalml/cla06-12-2026-01-46`](https://www.kaggle.com/code/sujalml/cla06-12-2026-01-46), [`daneshselwal/cla06-12-2026-07-16`](https://www.kaggle.com/code/daneshselwal/cla06-12-2026-07-16)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 7* has 191,125 labelled pixels and *Class 3* only 7,149. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/hisar-3/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Hisar-3 scene (1733×2647 pixels, 4 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## The notebooks

The study runs 12 notebooks in order. Each has its own page with what it does, the maths, worked examples and its results on this scene:

2. [00 · Baseline training](hisar-3-00.md)
3. [01 · Conformal prediction](hisar-3-01.md)
4. [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md)
5. [03 · Deep ensembles](hisar-3-03.md)
6. [04 · CREDIT: credal distillation](hisar-3-04.md)
7. [05 · CreDE: credal deep ensemble](hisar-3-05.md)
8. [06 · Multi-head training](hisar-3-06.md)
9. [07 · Multi-head conformal prediction (Multi-CP)](hisar-3-07.md)
10. [08 · DAPM training](hisar-3-08.md)
11. [09 · DAPM uncertainty](hisar-3-09.md)
12. [10 · Conformal prediction on DAPM](hisar-3-10.md)
13. [11 · Spatial Multi-CP (SCMCP)](hisar-3-11.md)

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/hisar_3mts_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb) (161 MB, on Hugging Face only: larger than GitHub's 100 MB file limit)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
