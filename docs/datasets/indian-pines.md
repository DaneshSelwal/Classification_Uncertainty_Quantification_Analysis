# Indian Pines

Example implementation · Hyperspectral (AVIRIS), Indiana, USA · 145×145 pixels · 220 bands · 16 classes · 10,249 labelled pixels

Data source: Baumgardner, M. F., Biehl, L. L., Landgrebe, D. A. (2015). 220 Band AVIRIS Hyperspectral Image Data Set: June 12, 1992 Indian Pine Test Site 3. Purdue University Research Repository. doi:10.4231/R7RX991C

Run `CLA23_11_2026_01_04`: **12/12 pipeline stages completed**, 3.6 h of Kaggle compute. Kernels: [`daneshselwal/cla23-11-2026-01-04`](https://www.kaggle.com/code/daneshselwal/cla23-11-2026-01-04).  
Trained models and full reports: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/indian_pines_uncertainty_quantification).

Leakage-free spatial block split (identical for every model and every stage): `Split mode: spatial_block  |  sizes: {'train': 3042, 'val': 985, 'cal': 1426, 'eval': 1385}`

## Classification (baseline models)

Held-out pixels (calibration ∪ evaluation), best validation checkpoint. Values as displayed by `00_baseline_training.ipynb`.

| Model | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE (15 bins) |
|---|---|---|---|---|---|---|
| AlexNet | 0.403 | 0.239 | 0.310 | 3.577 | 0.966 | 0.396 |
| GFNet | 0.688 | 0.582 | 0.648 | 1.473 | 0.492 | 0.176 |
| ViT | 0.646 | 0.527 | 0.600 | 1.765 | 0.615 | 0.276 |

## Conformal prediction

Target coverage **0.950** (α = 0.05). Each cell: empirical coverage / average set size on the held-out evaluation pixels.

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.947 / 6.92 | 0.957 / 12.42 | 0.955 / 9.41 |
| RAPS | 0.967 / 8.02 | 0.954 / 12.77 | 0.976 / 10.30 |
| Class-conditional CP | 0.885 / 8.81 | 0.960 / 8.29 | 0.943 / 8.73 |
| Clustered CP | 0.956 / 7.49 | 0.960 / 11.62 | 0.958 / 10.38 |
| RC3P | 0.892 / 7.95 | 0.941 / 7.23 | 0.947 / 6.95 |

## Spatially-aware conformal prediction (SACP)

| Model | window 3×3 | window 5×5 | window 7×7 | window 9×9 |
|---|---|---|---|---|
| AlexNet | 0.959 / 7.18 | 0.952 / 7.05 | 0.946 / 7.05 | 0.911 / 6.12 |
| GFNet | 0.971 / 11.48 | 0.977 / 8.47 | 0.981 / 5.45 | 0.981 / 4.35 |
| ViT | 0.951 / 6.90 | 0.955 / 6.29 | 0.949 / 4.27 | 0.956 / 4.00 |

## Multi-head conformal prediction (Multi-CP, Bonferroni joint set)

| Model | Score | Joint coverage | Avg set size | Uncertain-pixel rate (scene) |
|---|---|---|---|---|
| AlexNet | RAPS | 0.997 | 14.93 | 0.893 |
| AlexNet | SAPS | 0.994 | 14.63 | 0.653 |
| GFNet | RAPS | 0.984 | 10.39 | 0.188 |
| GFNet | SAPS | 0.981 | 10.02 | 0.125 |
| ViT | RAPS | 0.994 | 12.99 | 0.241 |
| ViT | SAPS | 0.998 | 12.74 | 0.425 |

## Credal methods (CreDE, CREDIT)

Credal sets by interval dominance (a class stays unless another class is certainly better). These sets carry **no coverage guarantee**; they are reported for comparison.

| Method | Model | Coverage | Avg set size | Mean class coverage |
|---|---|---|---|---|
| CreDE | AlexNet | 0.677 | 3.40 | 0.538 |
| CreDE | GFNet | 0.799 | 1.37 | 0.755 |
| CreDE | ViT | 0.904 | 3.83 | 0.847 |
| CREDIT | AlexNet | 0.471 | 1.96 | 0.262 |
| CREDIT | GFNet | 0.729 | 1.00 | 0.655 |
| CREDIT | ViT | 0.638 | 1.13 | 0.496 |

## DAPM (diffusion)

Diffusion-based DAPM, 30 posterior draws per pixel; a pixel is *uncertain* when more than 5 % of the draws change its predicted class (flip rate).

| Backbone | Accuracy (held-out) | Uncertain-pixel rate | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.384 | 0.307 | 0.285 |
| GFNet | 0.718 | 0.137 | 0.659 |
| ViT | 0.643 | 0.054 | 0.591 |

**Conformal prediction on DAPM probabilities**

| Backbone | Method | Coverage | Avg set size |
|---|---|---|---|
| AlexNet | ClassConditionalConformal | 0.884 | 10.24 |
| GFNet | ClassConditionalConformal | 0.971 | 7.19 |
| ViT | ClassConditionalConformal | 0.952 | 9.39 |
| AlexNet | ClusteredConformal | 0.931 | 10.68 |
| GFNet | ClusteredConformal | 0.960 | 7.39 |
| ViT | ClusteredConformal | 0.978 | 10.93 |
| AlexNet | RAPS | 0.963 | 12.59 |
| GFNet | RAPS | 0.967 | 5.40 |
| ViT | RAPS | 0.980 | 10.26 |
| AlexNet | RC3P | 0.918 | 10.70 |
| GFNet | RC3P | 0.944 | 5.78 |
| ViT | RC3P | 0.957 | 8.41 |
| AlexNet | SplitConformal | 0.926 | 10.72 |
| GFNet | SplitConformal | 0.970 | 5.92 |
| ViT | SplitConformal | 0.977 | 9.04 |

!!! note "Note on two result files"
    In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members, not the baseline models. The baseline numbers above are taken from the output of `00_baseline_training.ipynb`. Later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

## Figures

**Scene, ground truth and classification maps (stage 00)**

<p>
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell44_1.png" alt="Scene, ground truth and classification maps (stage 00)" width="32%">
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell44_2.png" alt="Scene, ground truth and classification maps (stage 00)" width="32%">
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell44_3.png" alt="Scene, ground truth and classification maps (stage 00)" width="32%">
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell44_4.png" alt="Scene, ground truth and classification maps (stage 00)" width="32%">
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell44_5.png" alt="Scene, ground truth and classification maps (stage 00)" width="32%">
</p>

**Confusion matrices (stage 00)**

<p>
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell39_2.png" alt="Confusion matrices (stage 00)" width="70%">
</p>

**Calibration metrics (stage 00)**

<p>
<img src="../../assets/indian-pines/figures/notebooks/00_baseline_training/cell39_1.png" alt="Calibration metrics (stage 00)" width="70%">
</p>

**Split CP: predictions with the 95 % uncertainty mask (grey = set has more than one class) — left to right: AlexNet, GFNet, ViT**

<p>
<img src="../../assets/indian-pines/figures/reports/dapm_conformal_reports_all_models/Split_AlexNet_3.png" alt="Split CP: predictions with the 95 % uncertainty mask (grey = set has more than one class) — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/reports/dapm_conformal_reports_all_models/Split_GFNet_3.png" alt="Split CP: predictions with the 95 % uncertainty mask (grey = set has more than one class) — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/reports/dapm_conformal_reports_all_models/Split_ViT_3.png" alt="Split CP: predictions with the 95 % uncertainty mask (grey = set has more than one class) — left to right: AlexNet, GFNet, ViT" width="32%">
</p>

**SACP (window 5×5): predictions with the 95 % uncertainty mask — left to right: AlexNet, GFNet, ViT**

<p>
<img src="../../assets/indian-pines/figures/reports/conformal_reports_SACP_ws5_all_models/SACP_AlexNet_3.png" alt="SACP (window 5×5): predictions with the 95 % uncertainty mask — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/reports/conformal_reports_SACP_ws5_all_models/SACP_GFNet_3.png" alt="SACP (window 5×5): predictions with the 95 % uncertainty mask — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/reports/conformal_reports_SACP_ws5_all_models/SACP_ViT_3.png" alt="SACP (window 5×5): predictions with the 95 % uncertainty mask — left to right: AlexNet, GFNet, ViT" width="32%">
</p>

**DAPM: certain vs uncertain pixels (flip rate > 0.05) — left to right: AlexNet, GFNet, ViT**

<p>
<img src="../../assets/indian-pines/figures/reports/dapm_full_reports_all_models/DAPM_AlexNet_1.png" alt="DAPM: certain vs uncertain pixels (flip rate > 0.05) — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/reports/dapm_full_reports_all_models/DAPM_GFNet_1.png" alt="DAPM: certain vs uncertain pixels (flip rate > 0.05) — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/reports/dapm_full_reports_all_models/DAPM_ViT_1.png" alt="DAPM: certain vs uncertain pixels (flip rate > 0.05) — left to right: AlexNet, GFNet, ViT" width="32%">
</p>

**CreDE uncertainty maps (TU / AU / EU) — left to right: AlexNet, GFNet, ViT**

<p>
<img src="../../assets/indian-pines/figures/ensemble/results/AlexNet_CNN_CreDE_spatial_maps.png" alt="CreDE uncertainty maps (TU / AU / EU) — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/ensemble/results/GFNet_CreDE_spatial_maps.png" alt="CreDE uncertainty maps (TU / AU / EU) — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/ensemble/results/ViT_UNet_CreDE_spatial_maps.png" alt="CreDE uncertainty maps (TU / AU / EU) — left to right: AlexNet, GFNet, ViT" width="32%">
</p>

**CREDIT uncertainty maps — left to right: AlexNet, GFNet, ViT**

<p>
<img src="../../assets/indian-pines/figures/AlexNet_CNN_CREDIT_spatial_maps.png" alt="CREDIT uncertainty maps — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/GFNet_CREDIT_spatial_maps.png" alt="CREDIT uncertainty maps — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/ViT_UNet_CREDIT_spatial_maps.png" alt="CREDIT uncertainty maps — left to right: AlexNet, GFNet, ViT" width="32%">
</p>

**Multi-CP (RAPS) prediction map, uncertain pixels marked — left to right: AlexNet, GFNet, ViT**

<p>
<img src="../../assets/indian-pines/figures/AlexNet_CNN_MultiHead_RAPS_prediction_map.png" alt="Multi-CP (RAPS) prediction map, uncertain pixels marked — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/GFNet_MultiHead_RAPS_prediction_map.png" alt="Multi-CP (RAPS) prediction map, uncertain pixels marked — left to right: AlexNet, GFNet, ViT" width="32%">
<img src="../../assets/indian-pines/figures/ViT_UNet_MultiHead_RAPS_prediction_map.png" alt="Multi-CP (RAPS) prediction map, uncertain pixels marked — left to right: AlexNet, GFNet, ViT" width="32%">
</p>

## Executed notebooks

The notebooks exactly as they ran on Kaggle, with every cell output:

* [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
* [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
* [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
* [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
* [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
* [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
* [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
* [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
* [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
* [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
* [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
* [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

Every result file is listed with its SHA-256 in [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/indian_pines_uncertainty_quantification/results/MANIFEST.json).
