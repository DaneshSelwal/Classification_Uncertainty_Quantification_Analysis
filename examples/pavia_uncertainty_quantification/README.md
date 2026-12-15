# Pavia Centre

*Example implementation* · Hyperspectral (ROSIS), Pavia, Italy

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.991, Cohen's κ 0.987); the three backbones span accuracy 0.971–0.991.
* **Conformal prediction:** 1 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 0.93–0.99 classes out of 9.
* **DAPM:** the share of scene pixels flagged uncertain is 6% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

**Table 1.** Dataset and run.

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

<p align="center"><img src="report/fig01_scene.png" alt="Figure 1" width="100%"></p>

**Figure 1.** The Pavia Centre scene (1096×715 pixels, 102 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 9 classes. The colours in (c) are the class colours used in every map below.

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.971 | 0.906 | 0.959 | 0.121 | 0.049 | 0.022 |
| GFNet | 0.987 | 0.954 | 0.982 | 0.064 | 0.022 | 0.010 |
| ViT | 0.991 | 0.966 | 0.987 | 0.078 | 0.018 | 0.035 |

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
| Split CP | 0.926 / 0.93 | 0.929 / 0.94 | 0.928 / 0.94 |
| RAPS | 0.935 / 0.99 | 0.943 / 0.97 | 0.945 / 0.96 |
| Class-conditional CP | 0.939 / 0.98 | 0.931 / 0.95 | 0.944 / 0.95 |
| Clustered CP | 0.940 / 0.99 | 0.938 / 0.95 | 0.933 / 0.94 |
| RC3P | 0.940 / 0.98 | 0.933 / 0.95 | 0.946 / 0.96 |

> **Coverage below target.** Coverage of all 15 method–backbone combinations ranges from 0.926 to 0.946, below the 0.95 target by more than the sampling error of the 18,520 evaluation pixels (about 0.002); only RC3P on ViT (0.946) comes within 0.005 of it. The shortfall comes from a few classes: with split CP on GFNet, *Asphalt* reaches 0.24, and on AlexNet *Self-Blocking Bricks* 0.27 and *Asphalt* 0.34. The likely reason is the spatial split: calibration and evaluation pixels come from different blocks, so they are not fully exchangeable. In the first run of this stage, with another training of the backbones, 2 of 15 combinations reached the target. The results are shown as the run produced them.

<p align="center"><img src="report/fig04_conformal_summary.png" alt="Figure 4" width="100%"></p>

**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, AlexNet needs 0.9 classes per pixel on average, the other backbones 0.9 (GFNet), 0.9 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<p align="center"><img src="report/fig05_conformal_per_class.png" alt="Figure 5" width="100%"></p>

**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.

Figure 6 maps the sets over the whole scene.

<p align="center"><img src="report/fig06_conformal_maps.png" alt="Figure 6" width="100%"></p>

**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

**Table 4.** SACP: coverage / average set size per window size.

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.929 / 0.97 | 0.931 / 0.97 | 0.931 / 0.97 | 0.932 / 0.97 |
| GFNet | 0.940 / 0.96 | 0.941 / 0.96 | 0.942 / 0.96 | 0.942 / 0.96 |
| ViT | 0.943 / 0.95 | 0.945 / 0.96 | 0.945 / 0.96 | 0.945 / 0.96 |

<p align="center"><img src="report/fig07_sacp_windows.png" alt="Figure 7" width="100%"></p>

**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.977 | 4.89 | 18% |
| AlexNet | SAPS | 0.979 | 4.31 | 12% |
| GFNet | RAPS | 0.985 | 1.32 | 23% |
| GFNet | SAPS | 0.984 | 1.93 | 16% |
| ViT | RAPS | 0.960 | 1.55 | 20% |
| ViT | SAPS | 0.984 | 1.30 | 21% |

<p align="center"><img src="report/fig08_multicp_maps.png" alt="Figure 8" width="100%"></p>

**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.

<p align="center"><img src="report/fig09_multicp_pixel_counts.png" alt="Figure 9" width="100%"></p>

**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.950 | 1.13 |
| CreDE | GFNet | 0.993 | 1.01 |
| CreDE | ViT | 0.993 | 1.02 |
| CREDIT | AlexNet | 0.908 | 1.07 |
| CREDIT | GFNet | 0.924 | 1.00 |
| CREDIT | ViT | 0.916 | 1.00 |

<p align="center"><img src="report/fig10_credal_decomposition.png" alt="Figure 10" width="100%"></p>

**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).

<p align="center"><img src="report/fig11_credal_maps.png" alt="Figure 11" width="100%"></p>

**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble). The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map.

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

> **Note.** Stages 9–10 (DAPM uncertainty and DAPM conformal) were run in a later kernel with a retrained stage-0 baseline; that baseline's results are kept under `stage00_rerun/`.

**Table 7.** DAPM on labelled pixels.

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.981 | 6% | 0.944 |
| GFNet | 0.989 | 1% | 0.969 |
| ViT | 0.991 | 0% | 0.974 |

<p align="center"><img src="report/fig12_dapm_maps.png" alt="Figure 12" width="100%"></p>

**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.

Conformal prediction can also be applied to the DAPM probabilities:

**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.927 / 0.93 | 0.936 / 0.94 | 0.934 / 0.93 |
| RAPS | 0.941 / 1.01 | 0.943 / 0.96 | 0.945 / 0.96 |
| Class-conditional CP | 0.932 / 0.97 | 0.923 / 0.93 | 0.936 / 0.95 |
| Clustered CP | 0.932 / 0.94 | 0.935 / 0.94 | 0.935 / 0.94 |
| RC3P | 0.934 / 0.97 | 0.924 / 0.94 | 0.938 / 0.95 |

## Files

> **Model weights.** All model files of the published stages are on Hugging Face: the retrained baseline under `results/models/stage00_rerun/`, the 15 ensemble members under `results/models/ensembles/` and the three CREDIT networks under `results/models/credit/models/`. The model files of the first stage-0 run were not kept.

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/pavia_uncertainty_quantification/results) (same folder layout as here)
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
