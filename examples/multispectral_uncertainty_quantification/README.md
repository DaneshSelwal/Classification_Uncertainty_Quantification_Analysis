# ETM 108 Multispectral

*Example implementation* · Multispectral stack (108 features, Landsat ETM+), same scene as 6-Band

## Key results

* **Classification:** GFNet is the most accurate backbone (accuracy 0.862, Cohen's κ 0.812); the three backbones span accuracy 0.739–0.862.
* **Conformal prediction:** 12 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.69–5.02 classes out of 7.
* **DAPM:** the share of scene pixels flagged uncertain is 21% (AlexNet), 5% (GFNet), 2% (ViT).

## 1. Study area and reference data

**Table 1.** Dataset and run.

| Item | Value |
|---|---|
| Scene | 330 × 307 pixels |
| Spectral bands | 108 |
| Classes | 7 |
| Labelled pixels | 17,239 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 5717, 'val': 1543, 'cal': 2177, 'eval': 2164}` |
| Run | `CLA28_11_2026_19_39`, 12/12 stages completed, 3.1 h on Kaggle ([`daneshjangra/cla28-11-2026-19-39`](https://www.kaggle.com/code/daneshjangra/cla28-11-2026-19-39)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 0* has 7,310 labelled pixels and *Class 6* only 543. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<p align="center"><img src="report/fig01_scene.png" alt="Figure 1" width="100%"></p>

**Figure 1.** The ETM 108 Multispectral scene (330×307 pixels, 108 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 7 classes. The colours in (c) are the class colours used in every map below.

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.739 | 0.565 | 0.637 | 2.105 | 0.459 | 0.217 |
| GFNet | 0.862 | 0.742 | 0.812 | 0.579 | 0.235 | 0.094 |
| ViT | 0.852 | 0.696 | 0.796 | 0.719 | 0.270 | 0.098 |

<p align="center"><img src="report/fig02_classification_maps.png" alt="Figure 2" width="100%"></p>

**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<p align="center"><img src="report/fig03_class_area.png" alt="Figure 3" width="100%"></p>

**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.

> **Where the baseline numbers come from.** In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.949 / 2.83 | 0.975 / 2.20 | 0.970 / 5.02 |
| RAPS | 0.945 / 3.39 | 0.959 / 1.69 | 0.965 / 4.58 |
| Class-conditional CP | 0.942 / 3.41 | 0.947 / 3.44 | 0.959 / 4.09 |
| Clustered CP | 0.931 / 3.74 | 0.931 / 1.87 | 0.954 / 4.31 |
| RC3P | 0.957 / 3.30 | 0.950 / 2.93 | 0.953 / 3.40 |

<p align="center"><img src="report/fig04_conformal_summary.png" alt="Figure 4" width="100%"></p>

**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 2.2 classes per pixel on average, the other backbones 2.8 (AlexNet), 5.0 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<p align="center"><img src="report/fig05_conformal_per_class.png" alt="Figure 5" width="100%"></p>

**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 69% (AlexNet), 44% (GFNet), 91% (ViT).

<p align="center"><img src="report/fig06_conformal_maps.png" alt="Figure 6" width="100%"></p>

**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

**Table 4.** SACP: coverage / average set size per window size.

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.951 / 2.64 | 0.945 / 2.41 | 0.937 / 2.37 | 0.935 / 2.30 |
| GFNet | 0.965 / 1.63 | 0.959 / 1.37 | 0.958 / 1.35 | 0.960 / 1.38 |
| ViT | 0.970 / 4.35 | 0.959 / 3.71 | 0.957 / 3.45 | 0.958 / 2.96 |

<p align="center"><img src="report/fig07_sacp_windows.png" alt="Figure 7" width="100%"></p>

**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.982 | 3.58 | 56% |
| AlexNet | SAPS | 0.980 | 3.98 | 46% |
| GFNet | RAPS | 0.983 | 4.50 | 57% |
| GFNet | SAPS | 0.973 | 4.16 | 40% |
| ViT | RAPS | 0.981 | 3.50 | 49% |
| ViT | SAPS | 0.977 | 3.61 | 45% |

<p align="center"><img src="report/fig08_multicp_maps.png" alt="Figure 8" width="100%"></p>

**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.

<p align="center"><img src="report/fig09_multicp_pixel_counts.png" alt="Figure 9" width="100%"></p>

**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.804 | 1.67 |
| CreDE | GFNet | 0.887 | 1.13 |
| CreDE | ViT | 0.920 | 1.38 |
| CREDIT | AlexNet | 0.735 | 2.20 |
| CREDIT | GFNet | 0.844 | 1.00 |
| CREDIT | ViT | 0.844 | 1.01 |

<p align="center"><img src="report/fig10_credal_decomposition.png" alt="Figure 10" width="100%"></p>

**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).

<p align="center"><img src="report/fig11_credal_maps.png" alt="Figure 11" width="100%"></p>

**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble).

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

**Table 7.** DAPM on labelled pixels.

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.741 | 21% | 0.534 |
| GFNet | 0.861 | 5% | 0.723 |
| ViT | 0.854 | 2% | 0.680 |

<p align="center"><img src="report/fig12_dapm_maps.png" alt="Figure 12" width="100%"></p>

**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.

Conformal prediction can also be applied to the DAPM probabilities:

**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.931 / 2.43 | 0.971 / 2.65 | 0.983 / 5.15 |
| RAPS | 0.941 / 3.26 | 0.963 / 2.51 | 0.962 / 4.81 |
| Class-conditional CP | 0.934 / 2.77 | 0.957 / 2.50 | 0.963 / 3.99 |
| Clustered CP | 0.929 / 3.01 | 0.952 / 2.54 | 0.963 / 3.93 |
| RC3P | 0.927 / 2.55 | 0.959 / 2.12 | 0.963 / 3.85 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/multispectral_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](results/tables) · figures as saved by the run: [`results/figures`](results/figures) · checksums: [`MANIFEST.json`](results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
