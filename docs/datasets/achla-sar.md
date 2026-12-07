# Achla Multi-Temporal SAR

*Example implementation* · Multi-temporal SAR (VV + VH polarisation, December to March)

## Key results

* **Classification:** GFNet is the most accurate backbone (accuracy 0.798, Cohen's κ 0.760); the three backbones span accuracy 0.743–0.798.
* **Conformal prediction:** 10 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 2.30–9.75 classes out of 12.
* **DAPM:** the share of scene pixels flagged uncertain is 89% (AlexNet), 62% (GFNet), 28% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 964 × 1028 pixels |
| Spectral bands | 32 |
| Classes | 12 |
| Labelled pixels | 9,367 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 2912, 'val': 969, 'cal': 1246, 'eval': 1225}` |
| Run | `CLA28_11_2026_22_52`, 12/12 stages completed, 6.5 h on Kaggle ([`daneshjangra/cla28-11-2026-22-52`](https://www.kaggle.com/code/daneshjangra/cla28-11-2026-22-52)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 6* has 2,744 labelled pixels and *Class 4* only 113. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/achla-sar/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Achla Multi-Temporal SAR scene (964×1028 pixels, 32 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 12 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.743 | 0.503 | 0.695 | 0.904 | 0.358 | 0.090 |
| GFNet | 0.798 | 0.618 | 0.760 | 0.995 | 0.347 | 0.146 |
| ViT | 0.798 | 0.598 | 0.760 | 1.076 | 0.359 | 0.150 |

<figure markdown="span">
  ![Figure 2](../../assets/achla-sar/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background. Accuracy is measured on held-out pixels only. The three maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene or with smoothing, too coarse to read every pixel back exactly, so no per-class pixel counts are given for this dataset.</figcaption>
</figure>

!!! note "Where the baseline numbers come from"
    In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.966 / 3.73 | 0.976 / 3.73 | 0.955 / 8.56 |
| RAPS | 0.948 / 3.48 | 0.962 / 8.14 | 0.983 / 9.75 |
| Class-conditional CP | 0.919 / 3.93 | 0.935 / 5.87 | 0.929 / 5.88 |
| Clustered CP | 0.958 / 4.05 | 0.959 / 3.88 | 0.969 / 6.10 |
| RC3P | 0.918 / 2.30 | 0.934 / 5.93 | 0.953 / 4.41 |

<figure markdown="span">
  ![Figure 3](../../assets/achla-sar/fig03_conformal_summary.png)
  <figcaption markdown="span">**Figure 3.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 3.7 classes per pixel on average, the other backbones 3.7 (AlexNet), 8.6 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 4 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 4](../../assets/achla-sar/fig04_conformal_per_class.png)
  <figcaption markdown="span">**Figure 4.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 5 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 77% (AlexNet), 94% (GFNet), 93% (ViT).

<figure markdown="span">
  ![Figure 5](../../assets/achla-sar/fig05_conformal_maps.png)
  <figcaption markdown="span">**Figure 5.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.959 / 3.19 | 0.947 / 2.61 | 0.944 / 2.48 | 0.946 / 2.48 |
| GFNet | 0.965 / 4.98 | 0.967 / 3.91 | 0.967 / 3.05 | 0.968 / 2.98 |
| ViT | 0.979 / 8.24 | 0.980 / 7.89 | 0.976 / 6.81 | 0.968 / 5.05 |

<figure markdown="span">
  ![Figure 6](../../assets/achla-sar/fig06_sacp_windows.png)
  <figcaption markdown="span">**Figure 6.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.971 | 10.67 | 17% |
| AlexNet | SAPS | 0.967 | 10.33 | 45% |
| GFNet | RAPS | 0.992 | 6.91 | 46% |
| GFNet | SAPS | 0.979 | 6.48 | 11% |
| ViT | RAPS | 0.924 | 5.67 | 24% |
| ViT | SAPS | 0.912 | 4.45 | 12% |

<figure markdown="span">
  ![Figure 7](../../assets/achla-sar/fig07_multicp_maps.png)
  <figcaption markdown="span">**Figure 7.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 8](../../assets/achla-sar/fig08_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 8.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

<p class="table-caption" markdown="span">**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.</p>

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.781 | 4.51 |
| CreDE | GFNet | 0.821 | 1.12 |
| CreDE | ViT | 0.847 | 1.37 |
| CREDIT | AlexNet | 0.649 | 3.26 |
| CREDIT | GFNet | 0.781 | 1.01 |
| CREDIT | ViT | 0.703 | 1.55 |

<figure markdown="span">
  ![Figure 9](../../assets/achla-sar/fig09_credal_decomposition.png)
  <figcaption markdown="span">**Figure 9.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 10](../../assets/achla-sar/fig10_credal_maps.png)
  <figcaption markdown="span">**Figure 10.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble). The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map.</figcaption>
</figure>

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.756 | 89% | 0.562 |
| GFNet | 0.792 | 62% | 0.600 |
| ViT | 0.796 | 28% | 0.609 |

<figure markdown="span">
  ![Figure 11](../../assets/achla-sar/fig11_dapm_maps.png)
  <figcaption markdown="span">**Figure 11.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.958 / 2.69 | 0.980 / 5.94 | 0.971 / 4.33 |
| RAPS | 0.947 / 2.70 | 0.992 / 10.03 | 0.982 / 6.23 |
| Class-conditional CP | 0.928 / 3.63 | 0.927 / 5.04 | 0.935 / 4.02 |
| Clustered CP | 0.952 / 3.09 | 0.959 / 5.02 | 0.984 / 4.61 |
| RC3P | 0.925 / 2.43 | 0.919 / 3.85 | 0.944 / 4.27 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/achla_multi_temporal_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/achla_multi_temporal_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
