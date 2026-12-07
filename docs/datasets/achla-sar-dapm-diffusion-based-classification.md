# DAPM (diffusion-based classification)

*Achla Multi-Temporal SAR, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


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

