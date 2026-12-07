# Classification with three backbones

*372-Band Hyperspectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [00 · Baseline training](hisar-3-00.md).


Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.501 | 0.206 | 0.427 | 1.768 | 0.727 | 0.277 |
| GFNet | 0.821 | 0.707 | 0.798 | 0.954 | 0.285 | 0.091 |
| ViT | 0.896 | 0.830 | 0.883 | 0.483 | 0.181 | 0.066 |

<figure markdown="span">
  ![Figure 2](../../assets/372-band/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background. Accuracy is measured on held-out pixels only. The three maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene or with smoothing, too coarse to read every pixel back exactly, so no per-class pixel counts are given for this dataset. AlexNet's map assigns every pixel of the scene to one class although the test accuracy above is far higher than that class's share; the map is shown exactly as the run saved it.</figcaption>
</figure>

!!! note "Where the baseline numbers come from"
    In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

