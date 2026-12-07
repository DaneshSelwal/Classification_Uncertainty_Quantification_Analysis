# Classification with three backbones

*Hissar-25, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [00 · Baseline training](hisar-3-00.md).


Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. Their test performance is in the table below and their maps of the whole scene in Figure 2.

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.783 | 0.597 | 0.721 | 1.020 | 0.371 | 0.121 |
| GFNet | 0.857 | 0.777 | 0.814 | 0.664 | 0.255 | 0.105 |
| ViT | 0.815 | 0.639 | 0.757 | 0.551 | 0.269 | 0.049 |

<figure markdown="span">
  ![Figure 2](../../assets/hissar-25/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background. Accuracy is measured on held-out pixels only. The three maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene or with smoothing, too coarse to read every pixel back exactly, so no per-class pixel counts are given for this dataset.</figcaption>
</figure>

!!! note "Where the baseline numbers come from"
    In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and `<backbone>_classification_report.json` over the baseline files of the same name, so those files describe ensemble members. The numbers above are taken from the output of `00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not overwritten, so no uncertainty result is affected.

