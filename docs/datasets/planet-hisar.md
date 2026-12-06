# Planet Hisar

*Replication of the main study* · Same Hisar scene as Hisar-3, delivered as CSV (independent data pipeline)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.902, Cohen's κ 0.874); the three backbones span accuracy 0.764–0.902.
* **Conformal prediction:** 13 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.16–4.36 classes out of 8.
* **DAPM:** the share of scene pixels flagged uncertain is 59% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 1733 × 2647 pixels |
| Spectral bands | 4 |
| Classes | 8 |
| Labelled pixels | 497,400 |
| Run | `CLA06_12_2026_03_32`, 12/12 stages completed, 34.4 h on Kaggle ([`daneshselwal/cla29-11-2026-07-51`](https://www.kaggle.com/code/daneshselwal/cla29-11-2026-07-51), [`daneshjangra/cla05-12-2026-10-34`](https://www.kaggle.com/code/daneshjangra/cla05-12-2026-10-34), [`sujalml/cla05-12-2026-10-35`](https://www.kaggle.com/code/sujalml/cla05-12-2026-10-35), [`daneshjangra/cla05-12-2026-23-38`](https://www.kaggle.com/code/daneshjangra/cla05-12-2026-23-38), [`daneshjangra/cla06-12-2026-03-32`](https://www.kaggle.com/code/daneshjangra/cla06-12-2026-03-32)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 7* has 191,125 labelled pixels and *Class 3* only 7,149. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/planet-hisar/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Planet Hisar scene (1733×2647 pixels, 4 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.764 | 0.474 | 0.688 | 1.612 | 0.446 | 0.169 |
| GFNet | 0.898 | 0.859 | 0.868 | 0.408 | 0.172 | 0.062 |
| ViT | 0.902 | 0.859 | 0.874 | 0.437 | 0.171 | 0.044 |

<figure markdown="span">
  ![Figure 2](../../assets/planet-hisar/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.</figcaption>
</figure>

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<figure markdown="span">
  ![Figure 3](../../assets/planet-hisar/fig03_class_area.png)
  <figcaption markdown="span">**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.</figcaption>
</figure>

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.956 / 4.36 | 0.947 / 1.16 | 0.950 / 1.35 |
| RAPS | 0.957 / 4.07 | 0.946 / 1.17 | 0.952 / 1.53 |
| Class-conditional CP | 0.953 / 3.37 | 0.941 / 1.53 | 0.953 / 2.88 |
| Clustered CP | 0.954 / 3.24 | 0.946 / 1.16 | 0.950 / 2.24 |
| RC3P | 0.959 / 3.30 | 0.942 / 1.59 | 0.954 / 2.54 |

<figure markdown="span">
  ![Figure 4](../../assets/planet-hisar/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 1.2 classes per pixel on average, the other backbones 4.4 (AlexNet), 1.4 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/planet-hisar/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene.

<figure markdown="span">
  ![Figure 6](../../assets/planet-hisar/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.</figcaption>
</figure>

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.958 / 4.34 | 0.958 / 4.30 | 0.958 / 4.23 | 0.958 / 4.17 |
| GFNet | 0.947 / 1.14 | 0.947 / 1.12 | 0.947 / 1.10 | 0.947 / 1.09 |
| ViT | 0.952 / 1.14 | 0.952 / 1.12 | 0.953 / 1.10 | 0.953 / 1.09 |

<figure markdown="span">
  ![Figure 7](../../assets/planet-hisar/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.984 | 4.68 | 58% |
| AlexNet | SAPS | 0.983 | 4.72 | 14% |
| GFNet | RAPS | 0.983 | 3.07 | 15% |
| GFNet | SAPS | 0.991 | 3.84 | 27% |
| ViT | RAPS | 0.989 | 4.04 | 60% |
| ViT | SAPS | 0.990 | 4.17 | 24% |

<figure markdown="span">
  ![Figure 8](../../assets/planet-hisar/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 9](../../assets/planet-hisar/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

<p class="table-caption" markdown="span">**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.</p>

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.870 | 1.46 |
| CreDE | GFNet | 0.946 | 1.16 |
| CreDE | ViT | 0.955 | 1.29 |
| CREDIT | AlexNet | 0.852 | 1.39 |
| CREDIT | GFNet | 0.782 | 1.00 |
| CREDIT | ViT | 0.773 | 1.00 |

<figure markdown="span">
  ![Figure 10](../../assets/planet-hisar/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.844 | 59% | 0.690 |
| GFNet | 0.901 | 1% | 0.854 |
| ViT | 0.904 | 0% | 0.852 |

<figure markdown="span">
  ![Figure 11](../../assets/planet-hisar/fig11_dapm_maps.png)
  <figcaption markdown="span">**Figure 11.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.951 / 1.71 | 0.951 / 1.19 | 0.950 / 1.50 |
| RAPS | 0.951 / 1.86 | 0.950 / 1.20 | 0.951 / 1.53 |
| Class-conditional CP | 0.952 / 2.32 | 0.944 / 2.11 | 0.951 / 2.39 |
| Clustered CP | 0.952 / 1.79 | 0.948 / 1.84 | 0.954 / 1.92 |
| RC3P | 0.952 / 2.33 | 0.946 / 1.79 | 0.952 / 2.33 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/planet_data_hisar_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb) (161 MB, on Hugging Face only: larger than GitHub's 100 MB file limit)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/planet_data_hisar_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
