# 372-Band Hyperspectral

*Example implementation* · Hyperspectral (372 bands)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.896, Cohen's κ 0.883); the three backbones span accuracy 0.501–0.896.
* **Conformal prediction:** 5 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.31–6.99 classes out of 13.
* **DAPM:** the share of scene pixels flagged uncertain is 91% (AlexNet), 63% (GFNet), 36% (ViT).

## 1. Study area and reference data

**Table 1.** Dataset and run.

| Item | Value |
|---|---|
| Scene | 1101 × 566 pixels |
| Spectral bands | 372 |
| Classes | 13 |
| Labelled pixels | 7,849 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 2587, 'val': 730, 'cal': 1077, 'eval': 994}` |
| Run | `CLA29_11_2026_05_08`, 12/12 stages completed, 9.2 h on Kaggle ([`sujalml/cla29-11-2026-05-08`](https://www.kaggle.com/code/sujalml/cla29-11-2026-05-08)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 12* has 1,551 labelled pixels and *Class 1* only 170. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<p align="center"><img src="report/fig01_scene.png" alt="Figure 1" width="100%"></p>

**Figure 1.** The 372-Band Hyperspectral scene (1101×566 pixels, 372 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 13 classes. The colours in (c) are the class colours used in every map below.

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.501 | 0.206 | 0.427 | 1.768 | 0.727 | 0.277 |
| GFNet | 0.821 | 0.707 | 0.798 | 0.954 | 0.285 | 0.091 |
| ViT | 0.896 | 0.830 | 0.883 | 0.483 | 0.181 | 0.066 |

<p align="center"><img src="report/fig02_classification_maps.png" alt="Figure 2" width="100%"></p>

**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background. Accuracy is measured on held-out pixels only. The three maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene or with smoothing, too coarse to read every pixel back exactly, so no per-class pixel counts are given for this dataset. AlexNet's map assigns every pixel of the scene to one class although the test accuracy above is far higher than that class's share; the map is shown exactly as the run saved it.

> **Where the baseline numbers come from.** In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.980 / 4.31 | 0.949 / 6.71 | 0.932 / 1.31 |
| RAPS | 0.964 / 5.45 | 0.946 / 6.99 | 0.922 / 1.33 |
| Class-conditional CP | 0.815 / 3.15 | 0.934 / 2.45 | 0.896 / 3.54 |
| Clustered CP | 0.855 / 3.90 | 0.923 / 3.44 | 0.970 / 4.13 |
| RC3P | 0.837 / 3.10 | 0.945 / 2.65 | 0.907 / 2.95 |

<p align="center"><img src="report/fig03_conformal_summary.png" alt="Figure 3" width="100%"></p>

**Figure 3.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 1.3 classes per pixel on average, the other backbones 4.3 (AlexNet), 6.7 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 4 breaks split-CP coverage down by class.

<p align="center"><img src="report/fig04_conformal_per_class.png" alt="Figure 4" width="100%"></p>

**Figure 4.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this. Classes without held-out pixels are omitted (Class 1).

Figure 5 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 82% (AlexNet), 98% (GFNet).

<p align="center"><img src="report/fig05_conformal_maps.png" alt="Figure 5" width="100%"></p>

**Figure 5.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

**Table 4.** SACP: coverage / average set size per window size.

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.975 / 4.38 | 0.965 / 4.36 | 0.960 / 4.48 | 0.954 / 4.66 |
| GFNet | 0.955 / 6.48 | 0.959 / 4.46 | 0.954 / 3.66 | 0.948 / 3.00 |
| ViT | 0.941 / 1.17 | 0.941 / 1.13 | 0.933 / 1.10 | 0.930 / 1.08 |

<p align="center"><img src="report/fig06_sacp_windows.png" alt="Figure 6" width="100%"></p>

**Figure 6.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.953 | 11.73 | 21% |
| AlexNet | SAPS | 0.970 | 12.09 | 33% |
| GFNet | RAPS | 0.985 | 5.97 | 16% |
| GFNet | SAPS | 0.985 | 6.06 | 33% |
| ViT | RAPS | 0.974 | 7.94 | 22% |
| ViT | SAPS | 0.970 | 7.71 | 11% |

<p align="center"><img src="report/fig07_multicp_maps.png" alt="Figure 7" width="100%"></p>

**Figure 7.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.

<p align="center"><img src="report/fig08_multicp_pixel_counts.png" alt="Figure 8" width="100%"></p>

**Figure 8.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.557 | 3.19 |
| CreDE | GFNet | 0.860 | 1.48 |
| CreDE | ViT | 0.847 | 1.36 |
| CREDIT | AlexNet | 0.677 | 8.27 |
| CREDIT | GFNet | 0.588 | 1.01 |
| CREDIT | ViT | 0.613 | 1.50 |

<p align="center"><img src="report/fig09_credal_decomposition.png" alt="Figure 9" width="100%"></p>

**Figure 9.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).

<p align="center"><img src="report/fig10_credal_maps.png" alt="Figure 10" width="100%"></p>

**Figure 10.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble). The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map.

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

**Table 7.** DAPM on labelled pixels.

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.540 | 91% | 0.339 |
| GFNet | 0.873 | 63% | 0.790 |
| ViT | 0.901 | 36% | 0.848 |

<p align="center"><img src="report/fig11_dapm_maps.png" alt="Figure 11" width="100%"></p>

**Figure 11.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.

Conformal prediction can also be applied to the DAPM probabilities:

**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.956 / 3.79 | 0.961 / 1.27 | 0.920 / 1.31 |
| RAPS | 0.965 / 4.57 | 0.947 / 1.39 | 0.911 / 1.44 |
| Class-conditional CP | 0.856 / 2.87 | 0.894 / 1.39 | 0.904 / 2.63 |
| Clustered CP | 0.925 / 3.71 | 0.924 / 1.37 | 0.922 / 2.37 |
| RC3P | 0.861 / 2.92 | 0.900 / 1.41 | 0.898 / 2.60 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/372_band_uncertainty_quantification/results) (same folder layout as here)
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
