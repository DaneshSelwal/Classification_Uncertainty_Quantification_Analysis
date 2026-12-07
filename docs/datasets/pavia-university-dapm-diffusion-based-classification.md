# DAPM (diffusion-based classification)

*Pavia University, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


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

