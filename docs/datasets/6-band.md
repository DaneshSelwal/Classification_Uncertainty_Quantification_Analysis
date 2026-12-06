# 6-Band Multispectral

*Example implementation* · Multispectral (6 bands)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.838, Cohen's κ 0.781); the three backbones span accuracy 0.735–0.838.
* **Conformal prediction:** 10 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 2.61–3.77 classes out of 7.
* **DAPM:** the share of scene pixels flagged uncertain is 7% (AlexNet), 2% (GFNet), 2% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 330 × 307 pixels |
| Spectral bands | 6 |
| Classes | 7 |
| Labelled pixels | 17,239 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 5717, 'val': 1543, 'cal': 2177, 'eval': 2164}` |
| Run | `CLA29_11_2026_05_34`, 12/12 stages completed, 4.6 h on Kaggle ([`daneshjangra/cla29-11-2026-05-34`](https://www.kaggle.com/code/daneshjangra/cla29-11-2026-05-34)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 0* has 7,310 labelled pixels and *Class 6* only 543. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/6-band/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The 6-Band Multispectral scene (330×307 pixels, 6 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 7 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.735 | 0.573 | 0.636 | 1.552 | 0.443 | 0.196 |
| GFNet | 0.832 | 0.691 | 0.767 | 0.799 | 0.297 | 0.125 |
| ViT | 0.838 | 0.682 | 0.781 | 0.716 | 0.287 | 0.108 |

<figure markdown="span">
  ![Figure 2](../../assets/6-band/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.</figcaption>
</figure>

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<figure markdown="span">
  ![Figure 3](../../assets/6-band/fig03_class_area.png)
  <figcaption markdown="span">**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.</figcaption>
</figure>

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.970 / 3.05 | 0.958 / 2.61 | 0.954 / 3.55 |
| RAPS | 0.933 / 3.06 | 0.966 / 3.75 | 0.968 / 3.67 |
| Class-conditional CP | 0.944 / 2.80 | 0.962 / 3.42 | 0.970 / 3.52 |
| Clustered CP | 0.943 / 3.07 | 0.955 / 3.63 | 0.939 / 3.65 |
| RC3P | 0.940 / 2.90 | 0.970 / 3.77 | 0.969 / 3.39 |

<figure markdown="span">
  ![Figure 4](../../assets/6-band/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 2.6 classes per pixel on average, the other backbones 3.1 (AlexNet), 3.6 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/6-band/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 70% (AlexNet), 65% (GFNet), 78% (ViT).

<figure markdown="span">
  ![Figure 6](../../assets/6-band/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.964 / 2.68 | 0.965 / 2.87 | 0.972 / 3.04 | 0.969 / 3.08 |
| GFNet | 0.963 / 3.15 | 0.964 / 2.81 | 0.955 / 2.13 | 0.952 / 2.07 |
| ViT | 0.955 / 2.58 | 0.954 / 2.07 | 0.955 / 1.79 | 0.953 / 1.77 |

<figure markdown="span">
  ![Figure 7](../../assets/6-band/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.980 | 5.41 | 39% |
| AlexNet | SAPS | 0.973 | 5.00 | 15% |
| GFNet | RAPS | 0.996 | 6.11 | 16% |
| GFNet | SAPS | 0.997 | 6.16 | 26% |
| ViT | RAPS | 0.984 | 5.43 | 41% |
| ViT | SAPS | 0.975 | 4.50 | 23% |

<figure markdown="span">
  ![Figure 8](../../assets/6-band/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 9](../../assets/6-band/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

In this run CREDIT and CreDE were trained for ViT only, and the coverage of the credal sets was not recorded; only the uncertainty decomposition is shown.

<figure markdown="span">
  ![Figure 10](../../assets/6-band/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 11](../../assets/6-band/fig11_credal_maps.png)
  <figcaption markdown="span">**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Left: CREDIT (single network with credal output). Right: CreDE (credal set from a deep ensemble).</figcaption>
</figure>

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 6.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.750 | 7% | 0.583 |
| GFNet | 0.843 | 2% | 0.685 |
| ViT | 0.835 | 2% | 0.680 |

<figure markdown="span">
  ![Figure 12](../../assets/6-band/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 7.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.962 / 2.95 | 0.975 / 2.52 | 0.953 / 2.37 |
| RAPS | 0.945 / 3.55 | 0.962 / 2.78 | 0.958 / 3.26 |
| Class-conditional CP | 0.948 / 2.83 | 0.972 / 2.75 | 0.931 / 2.33 |
| Clustered CP | 0.945 / 3.25 | 0.976 / 2.54 | 0.929 / 2.58 |
| RC3P | 0.944 / 2.61 | 0.977 / 2.79 | 0.934 / 2.09 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/6_band_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/6_band_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
