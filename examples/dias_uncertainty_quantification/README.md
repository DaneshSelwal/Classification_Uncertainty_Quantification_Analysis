# DIAS (65 bands)

*Example implementation* · Hyperspectral (65 bands)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.936, Cohen's κ 0.923); the three backbones span accuracy 0.810–0.936.
* **Conformal prediction:** 10 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.04–4.08 classes out of 8.
* **DAPM:** the share of scene pixels flagged uncertain is 55% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

**Table 1.** Dataset and run.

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

<p align="center"><img src="report/fig01_scene.png" alt="Figure 1" width="100%"></p>

**Figure 1.** The DIAS (65 bands) scene (512×512 pixels, 65 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.810 | 0.615 | 0.767 | 1.086 | 0.325 | 0.135 |
| GFNet | 0.932 | 0.868 | 0.918 | 0.308 | 0.116 | 0.039 |
| ViT | 0.936 | 0.880 | 0.923 | 0.301 | 0.113 | 0.014 |

<p align="center"><img src="report/fig02_classification_maps.png" alt="Figure 2" width="100%"></p>

**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<p align="center"><img src="report/fig03_class_area.png" alt="Figure 3" width="100%"></p>

**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.978 / 3.01 | 0.957 / 1.07 | 0.952 / 1.04 |
| RAPS | 0.952 / 4.08 | 0.958 / 1.08 | 0.949 / 1.07 |
| Class-conditional CP | 0.917 / 2.35 | 0.934 / 1.47 | 0.944 / 2.80 |
| Clustered CP | 0.948 / 2.68 | 0.950 / 1.13 | 0.949 / 1.06 |
| RC3P | 0.908 / 2.20 | 0.937 / 1.49 | 0.946 / 2.19 |

> **Coverage below target.** Class-conditional CP (all three backbones) and RC3P (AlexNet and GFNet) cover fewer pixels than the 0.95 target, by more than the sampling error of the evaluation set. The shortfall is concentrated in a few classes: with class-conditional CP on AlexNet, *Class 6* reaches 0.66 and *Class 5* 0.83. The likely reason is the spatial split: calibration and evaluation pixels come from different blocks, so they are not fully exchangeable, and methods that set one threshold per class are the most sensitive to this. Coverage also varies between trainings: in the first run of this stage, with another training of the same backbones, GFNet reached the target with both methods (0.950 and 0.952). The results are shown as the run produced them.

<p align="center"><img src="report/fig04_conformal_summary.png" alt="Figure 4" width="100%"></p>

**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 1.0 classes per pixel on average, the other backbones 3.0 (AlexNet), 1.1 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<p align="center"><img src="report/fig05_conformal_per_class.png" alt="Figure 5" width="100%"></p>

**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 80% (AlexNet), 18% (GFNet), 11% (ViT).

<p align="center"><img src="report/fig06_conformal_maps.png" alt="Figure 6" width="100%"></p>

**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

**Table 4.** SACP: coverage / average set size per window size.

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.971 / 2.91 | 0.969 / 2.92 | 0.963 / 2.89 | 0.961 / 2.82 |
| GFNet | 0.959 / 1.06 | 0.957 / 1.04 | 0.960 / 1.04 | 0.959 / 1.04 |
| ViT | 0.950 / 1.03 | 0.949 / 1.02 | 0.948 / 1.02 | 0.948 / 1.02 |

<p align="center"><img src="report/fig07_sacp_windows.png" alt="Figure 7" width="100%"></p>

**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.960 | 4.71 | 15% |
| AlexNet | SAPS | 0.960 | 4.35 | 22% |
| GFNet | RAPS | 0.988 | 4.67 | 83% |
| GFNet | SAPS | 0.982 | 4.12 | 29% |
| ViT | RAPS | 0.982 | 3.46 | 64% |
| ViT | SAPS | 0.984 | 4.20 | 19% |

<p align="center"><img src="report/fig08_multicp_maps.png" alt="Figure 8" width="100%"></p>

**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.

<p align="center"><img src="report/fig09_multicp_pixel_counts.png" alt="Figure 9" width="100%"></p>

**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.899 | 1.51 |
| CreDE | GFNet | 0.975 | 1.16 |
| CreDE | ViT | 0.986 | 1.41 |
| CREDIT | AlexNet | 0.862 | 1.29 |
| CREDIT | GFNet | 0.841 | 1.00 |
| CREDIT | ViT | 0.766 | 1.00 |

<p align="center"><img src="report/fig10_credal_decomposition.png" alt="Figure 10" width="100%"></p>

**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).

<p align="center"><img src="report/fig11_credal_maps.png" alt="Figure 11" width="100%"></p>

**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble).

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

**Table 7.** DAPM on labelled pixels.

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.835 | 55% | 0.699 |
| GFNet | 0.938 | 1% | 0.862 |
| ViT | 0.937 | 0% | 0.868 |

<p align="center"><img src="report/fig12_dapm_maps.png" alt="Figure 12" width="100%"></p>

**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.

Conformal prediction can also be applied to the DAPM probabilities:

**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.927 / 1.47 | 0.957 / 1.06 | 0.951 / 1.03 |
| RAPS | 0.936 / 1.66 | 0.957 / 1.06 | 0.951 / 1.03 |
| Class-conditional CP | 0.908 / 1.87 | 0.922 / 1.26 | 0.933 / 1.98 |
| Clustered CP | 0.928 / 1.69 | 0.944 / 1.10 | 0.934 / 1.24 |
| RC3P | 0.901 / 1.76 | 0.927 / 1.30 | 0.936 / 1.81 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/dias_uncertainty_quantification/results) (same folder layout as here)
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
