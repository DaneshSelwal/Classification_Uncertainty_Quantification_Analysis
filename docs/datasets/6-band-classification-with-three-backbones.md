# Classification with three backbones

*6-Band Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [00 · Baseline training](hisar-3-00.md).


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

