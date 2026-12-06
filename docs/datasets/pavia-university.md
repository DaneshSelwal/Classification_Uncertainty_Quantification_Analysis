# Pavia University

*Example implementation* · Hyperspectral (ROSIS), Pavia, Italy

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.958, Cohen's κ 0.943); the three backbones span accuracy 0.808–0.958.
* **Conformal prediction:** 0 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 0.93–1.55 classes out of 9.
* **DAPM:** the share of scene pixels flagged uncertain is 26% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 610 × 340 pixels |
| Spectral bands | 103 |
| Classes | 9 |
| Labelled pixels | 42,776 |
| Source | Grupo de Inteligencia Computacional (GIC), Universidad del País Vasco — Hyperspectral Remote Sensing Scenes |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 15874, 'val': 3655, 'cal': 5354, 'eval': 5355}` |
| Run | `CLA28_11_2026_19_40`, 12/12 stages completed, 9.3 h on Kaggle ([`sujalml/cla28-11-2026-19-40`](https://www.kaggle.com/code/sujalml/cla28-11-2026-19-40)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Meadows* has 18,649 labelled pixels and *Shadows* only 947. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/pavia-university/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Pavia University scene (610×340 pixels, 103 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 9 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.808 | 0.704 | 0.737 | 1.011 | 0.345 | 0.162 |
| GFNet | 0.951 | 0.948 | 0.934 | 0.248 | 0.090 | 0.030 |
| ViT | 0.958 | 0.954 | 0.943 | 0.216 | 0.075 | 0.019 |

<figure markdown="span">
  ![Figure 2](../../assets/pavia-university/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only. The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map.</figcaption>
</figure>

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<figure markdown="span">
  ![Figure 3](../../assets/pavia-university/fig03_class_area.png)
  <figcaption markdown="span">**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background. The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map and the counts are approximate (within a few per cent).</figcaption>
</figure>

!!! note "Where the baseline numbers come from"
    In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.919 / 1.45 | 0.913 / 0.96 | 0.906 / 0.94 |
| RAPS | 0.919 / 1.38 | 0.913 / 1.00 | 0.932 / 1.02 |
| Class-conditional CP | 0.919 / 1.48 | 0.922 / 0.99 | 0.932 / 1.55 |
| Clustered CP | 0.909 / 1.43 | 0.910 / 0.96 | 0.904 / 0.93 |
| RC3P | 0.923 / 1.47 | 0.927 / 1.00 | 0.931 / 1.35 |

<figure markdown="span">
  ![Figure 4](../../assets/pavia-university/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 0.9 classes per pixel on average, the other backbones 1.4 (AlexNet), 1.0 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/pavia-university/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 34% (AlexNet), 19% (GFNet), 20% (ViT).

<figure markdown="span">
  ![Figure 6](../../assets/pavia-university/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.923 / 1.62 | 0.936 / 1.96 | 0.947 / 2.31 | 0.959 / 2.63 |
| GFNet | 0.900 / 0.97 | 0.905 / 0.97 | 0.905 / 0.96 | 0.905 / 0.96 |
| ViT | 0.908 / 0.97 | 0.908 / 0.96 | 0.908 / 0.96 | 0.905 / 0.96 |

<figure markdown="span">
  ![Figure 7](../../assets/pavia-university/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.985 | 4.58 | 66% |
| AlexNet | SAPS | 0.979 | 3.48 | 48% |
| GFNet | RAPS | 0.958 | 2.32 | 15% |
| GFNet | SAPS | 0.976 | 2.42 | 14% |
| ViT | RAPS | 0.955 | 6.57 | 59% |
| ViT | SAPS | 0.961 | 6.15 | 17% |

<figure markdown="span">
  ![Figure 8](../../assets/pavia-university/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 9](../../assets/pavia-university/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

<p class="table-caption" markdown="span">**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.</p>

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.817 | 1.33 |
| CreDE | GFNet | 0.972 | 1.04 |
| CreDE | ViT | 0.984 | 1.12 |
| CREDIT | AlexNet | 0.690 | 1.20 |
| CREDIT | GFNet | 0.816 | 1.00 |
| CREDIT | ViT | 0.783 | 1.00 |

<figure markdown="span">
  ![Figure 10](../../assets/pavia-university/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 11](../../assets/pavia-university/fig11_credal_maps.png)
  <figcaption markdown="span">**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble).</figcaption>
</figure>

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.830 | 26% | 0.757 |
| GFNet | 0.951 | 1% | 0.944 |
| ViT | 0.958 | 0% | 0.950 |

<figure markdown="span">
  ![Figure 12](../../assets/pavia-university/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.913 / 1.32 | 0.909 / 0.96 | 0.907 / 0.94 |
| RAPS | 0.919 / 1.39 | 0.911 / 1.00 | 0.926 / 0.99 |
| Class-conditional CP | 0.905 / 1.39 | 0.925 / 1.03 | 0.925 / 1.55 |
| Clustered CP | 0.898 / 1.31 | 0.908 / 0.96 | 0.904 / 0.93 |
| RC3P | 0.910 / 1.39 | 0.929 / 1.04 | 0.929 / 1.56 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/pavia_university_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_university_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
