# DIAS (65 bands)

*Example implementation* · Hyperspectral (65 bands)

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.936, Cohen's κ 0.923); the three backbones span accuracy 0.810–0.936.
* **DAPM:** the share of scene pixels flagged uncertain is 55% (AlexNet), 1% (GFNet), 0% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 512 × 512 pixels |
| Spectral bands | 65 |
| Classes | 8 |
| Labelled pixels | 53,893 |
| Data split | `Split mode: spatial_block  |  sizes: {'train': 18585, 'val': 4855, 'cal': 6751, 'eval': 6745}` |
| Run | `CLA30_11_2026_09_02`, 12/12 stages completed, 20.5 h on Kaggle ([`daneshjangra/cla29-11-2026-19-22`](https://www.kaggle.com/code/daneshjangra/cla29-11-2026-19-22), [`daneshjangra/cla30-11-2026-09-02`](https://www.kaggle.com/code/daneshjangra/cla30-11-2026-09-02)) |
| Missing outputs | stages 1–5: Stages 1-5 (conformal prediction, SACP, deep ensembles, CREDIT, CreDE) ran in an earlier chained kernel (daneshselwal/cla28-11-2026-19-41) that was cancelled before Kaggle saved its output, so their notebooks and tables are not available. Stages 0 and 6-11 come from daneshjangra/cla29-11-2026-19-22 and daneshjangra/cla30-11-2026-09-02. |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 4* has 12,717 labelled pixels and *Class 6* only 1,595. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/dias/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The DIAS (65 bands) scene (512×512 pixels, 65 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Classification with three backbones

Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.810 | 0.615 | 0.767 | 1.086 | 0.325 | 0.135 |
| GFNet | 0.932 | 0.868 | 0.918 | 0.308 | 0.116 | 0.039 |
| ViT | 0.936 | 0.880 | 0.923 | 0.301 | 0.113 | 0.014 |

<figure markdown="span">
  ![Figure 2](../../assets/dias/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.</figcaption>
</figure>

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<figure markdown="span">
  ![Figure 3](../../assets/dias/fig03_class_area.png)
  <figcaption markdown="span">**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.</figcaption>
</figure>

## 5. Multi-head conformal prediction (Multi-CP)

Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 3.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.960 | 4.71 | 15% |
| AlexNet | SAPS | 0.960 | 4.35 | 22% |
| GFNet | RAPS | 0.988 | 4.67 | 83% |
| GFNet | SAPS | 0.982 | 4.12 | 29% |
| ViT | RAPS | 0.982 | 3.46 | 64% |
| ViT | SAPS | 0.984 | 4.20 | 19% |

<figure markdown="span">
  ![Figure 4](../../assets/dias/fig04_multicp_maps.png)
  <figcaption markdown="span">**Figure 4.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 5](../../assets/dias/fig05_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 5.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 7. DAPM (diffusion-based classification)

DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 4.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.835 | 55% | 0.699 |
| GFNet | 0.938 | 1% | 0.862 |
| ViT | 0.937 | 0% | 0.868 |

<figure markdown="span">
  ![Figure 6](../../assets/dias/fig06_dapm_maps.png)
  <figcaption markdown="span">**Figure 6.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 5.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.927 / 1.47 | 0.957 / 1.06 | 0.951 / 1.03 |
| RAPS | 0.936 / 1.66 | 0.957 / 1.06 | 0.951 / 1.03 |
| Class-conditional CP | 0.908 / 1.87 | 0.922 / 1.26 | 0.933 / 1.98 |
| Clustered CP | 0.928 / 1.69 | 0.944 / 1.10 | 0.934 / 1.24 |
| RC3P | 0.901 / 1.76 | 0.927 / 1.30 | 0.936 / 1.81 |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/dias_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/dias_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
