# DAPM (diffusion-based classification)

*Indian Pines, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.384 | 31% | 0.285 |
| GFNet | 0.718 | 14% | 0.659 |
| ViT | 0.643 | 5% | 0.591 |

<figure markdown="span">
  ![Figure 12](../../assets/indian-pines/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.926 / 10.72 | 0.970 / 5.92 | 0.977 / 9.04 |
| RAPS | 0.963 / 12.59 | 0.967 / 5.40 | 0.980 / 10.26 |
| Class-conditional CP | 0.884 / 10.24 | 0.971 / 7.19 | 0.952 / 9.39 |
| Clustered CP | 0.931 / 10.68 | 0.960 / 7.39 | 0.978 / 10.93 |
| RC3P | 0.918 / 10.70 | 0.944 / 5.78 | 0.957 / 8.41 |

