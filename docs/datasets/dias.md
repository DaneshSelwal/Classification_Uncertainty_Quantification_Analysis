# DIAS (65 bands)

*Example implementation* · Hyperspectral (65 bands)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.936, Cohen's κ 0.923); the three backbones span accuracy 0.810–0.936.
* **Conformal prediction:** 10 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.04–4.08 classes out of 8.
* **DAPM:** the share of scene pixels flagged uncertain is 55% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 512 × 512 pixels |
| Spectral bands | 65 |
| Classes | 8 |
| Labelled pixels | 53,893 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 18585, 'val': 4855, 'cal': 6751, 'eval': 6745}` |
| Run | `CLA30_11_2026_09_02`, 12/12 stages completed, 19.9 h on Kaggle ([`daneshjangra/cla29-11-2026-19-22`](https://www.kaggle.com/code/daneshjangra/cla29-11-2026-19-22), [`daneshjangra/cla30-11-2026-09-02`](https://www.kaggle.com/code/daneshjangra/cla30-11-2026-09-02), [`daneshjangra/cla13-12-2026-16-59`](https://www.kaggle.com/code/daneshjangra/cla13-12-2026-16-59), [`daneshselwal/cla13-12-2026-16-58`](https://www.kaggle.com/code/daneshselwal/cla13-12-2026-16-58), [`daneshselwal/cla14-12-2026-05-58`](https://www.kaggle.com/code/daneshselwal/cla14-12-2026-05-58)) |
| Run history | Stages 0 and 6–11 come from the runs of 29 and 30 November. Stages 1–5 were run again on 13–14 December 2026 with the notebooks of this repository and the same data and spatial split. Their first run (28 November) used an earlier training of the baseline models, and the model files of that run were not kept, so its results could not be reproduced from the published models. Stages 1–2 now use the published baseline models and stage 5 the published ensemble. The notebooks and tables of the first run remain in the [run logs on Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/dias_uncertainty_quantification/logs/v2.0_CLA30_11_2026_09_02). |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 4* has 12,717 labelled pixels and *Class 6* only 1,595. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/dias/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The DIAS (65 bands) scene (512×512 pixels, 65 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## Results

The results are split into these pages:

2. [Classification with three backbones](dias-classification-with-three-backbones.md)
3. [Conformal prediction](dias-conformal-prediction.md)
4. [Spatially-aware conformal prediction (SACP)](dias-spatially-aware-conformal-prediction-sacp.md)
5. [Multi-head conformal prediction (Multi-CP)](dias-multi-head-conformal-prediction-multi-cp.md)
6. [Credal methods: CREDIT and CreDE](dias-credal-methods-credit-and-crede.md)
7. [DAPM (diffusion-based classification)](dias-dapm-diffusion-based-classification.md)

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/dias_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
