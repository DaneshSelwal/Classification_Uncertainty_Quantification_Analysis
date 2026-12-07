# Pavia Centre

*Example implementation* · Hyperspectral (ROSIS), Pavia, Italy

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.990, Cohen's κ 0.986); the three backbones span accuracy 0.972–0.990.
* **Conformal prediction:** 2 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 0.93–0.99 classes out of 9.
* **DAPM:** the share of scene pixels flagged uncertain is 6% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 1096 × 715 pixels |
| Spectral bands | 102 |
| Classes | 9 |
| Labelled pixels | 148,152 |
| Source | Grupo de Inteligencia Computacional (GIC), Universidad del País Vasco — Hyperspectral Remote Sensing Scenes |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 53568, 'val': 13613, 'cal': 18522, 'eval': 18520}` |
| Run | `CLA30_11_2026_13_49`, 12/12 stages completed, 40.3 h on Kaggle ([`sujalml/cla28-11-2026-19-43`](https://www.kaggle.com/code/sujalml/cla28-11-2026-19-43), [`sujalml/cla29-11-2026-08-24`](https://www.kaggle.com/code/sujalml/cla29-11-2026-08-24), [`sujalml/cla29-11-2026-11-21`](https://www.kaggle.com/code/sujalml/cla29-11-2026-11-21), [`sujalml/cla30-11-2026-04-13`](https://www.kaggle.com/code/sujalml/cla30-11-2026-04-13), [`sujalml/cla30-11-2026-13-38`](https://www.kaggle.com/code/sujalml/cla30-11-2026-13-38), [`daneshjangra/cla30-11-2026-13-49`](https://www.kaggle.com/code/daneshjangra/cla30-11-2026-13-49)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Water* has 65,971 labelled pixels and *Self-Blocking Bricks* only 2,685. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/pavia-centre/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Pavia Centre scene (1096×715 pixels, 102 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 9 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.972 | 0.905 | 0.961 | 0.135 | 0.047 | 0.020 |
| GFNet | 0.989 | 0.962 | 0.984 | 0.069 | 0.020 | 0.006 |
| ViT | 0.990 | 0.964 | 0.986 | 0.086 | 0.020 | 0.031 |

<figure markdown="span">
  ![Figure 2](../../assets/pavia-centre/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.</figcaption>
</figure>

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<figure markdown="span">
  ![Figure 3](../../assets/pavia-centre/fig03_class_area.png)
  <figcaption markdown="span">**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.</figcaption>
</figure>

!!! note "Where the baseline numbers come from"
    In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

## 3. Conformal prediction

Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.930 / 0.94 | 0.925 / 0.94 | 0.952 / 0.96 |
| RAPS | 0.935 / 0.99 | 0.939 / 0.96 | 0.943 / 0.96 |
| Class-conditional CP | 0.932 / 0.99 | 0.930 / 0.94 | 0.932 / 0.94 |
| Clustered CP | 0.920 / 0.93 | 0.930 / 0.94 | 0.952 / 0.96 |
| RC3P | 0.936 / 0.97 | 0.933 / 0.94 | 0.934 / 0.95 |

<figure markdown="span">
  ![Figure 4](../../assets/pavia-centre/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 0.9 classes per pixel on average, the other backbones 0.9 (AlexNet), 1.0 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/pavia-centre/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene.

<figure markdown="span">
  ![Figure 6](../../assets/pavia-centre/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.</figcaption>
</figure>

## 4. Spatially-aware conformal prediction (SACP)

SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.933 / 0.97 | 0.936 / 0.97 | 0.936 / 0.97 | 0.936 / 0.97 |
| GFNet | 0.938 / 0.95 | 0.938 / 0.95 | 0.939 / 0.95 | 0.939 / 0.95 |
| ViT | 0.939 / 0.95 | 0.941 / 0.95 | 0.941 / 0.95 | 0.941 / 0.95 |

<figure markdown="span">
  ![Figure 7](../../assets/pavia-centre/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.977 | 4.89 | 18% |
| AlexNet | SAPS | 0.979 | 4.31 | 12% |
| GFNet | RAPS | 0.985 | 1.32 | 23% |
| GFNet | SAPS | 0.984 | 1.93 | 16% |
| ViT | RAPS | 0.960 | 1.55 | 20% |
| ViT | SAPS | 0.984 | 1.30 | 21% |

<figure markdown="span">
  ![Figure 8](../../assets/pavia-centre/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 9](../../assets/pavia-centre/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 6. Credal methods: CREDIT and CreDE

Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

<p class="table-caption" markdown="span">**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.</p>

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.948 | 1.34 |
| CreDE | GFNet | 0.993 | 1.01 |
| CreDE | ViT | 0.993 | 1.02 |
| CREDIT | AlexNet | 0.931 | 1.20 |
| CREDIT | GFNet | 0.941 | 1.00 |
| CREDIT | ViT | 0.899 | 1.01 |

<figure markdown="span">
  ![Figure 10](../../assets/pavia-centre/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 11](../../assets/pavia-centre/fig11_credal_maps.png)
  <figcaption markdown="span">**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble). The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map.</figcaption>
</figure>

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

> **Note.** Stages 9–10 (DAPM uncertainty and DAPM conformal) were run in a later kernel with a retrained stage-0 baseline; that baseline's results are kept under `stage00_rerun/`.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.981 | 6% | 0.944 |
| GFNet | 0.989 | 1% | 0.969 |
| ViT | 0.991 | 0% | 0.974 |

<figure markdown="span">
  ![Figure 12](../../assets/pavia-centre/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.927 / 0.93 | 0.936 / 0.94 | 0.934 / 0.93 |
| RAPS | 0.941 / 1.01 | 0.943 / 0.96 | 0.945 / 0.96 |
| Class-conditional CP | 0.932 / 0.97 | 0.923 / 0.93 | 0.936 / 0.95 |
| Clustered CP | 0.932 / 0.94 | 0.935 / 0.94 | 0.935 / 0.94 |
| RC3P | 0.934 / 0.97 | 0.924 / 0.94 | 0.938 / 0.95 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/pavia_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/pavia_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
