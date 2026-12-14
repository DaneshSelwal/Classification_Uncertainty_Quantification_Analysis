# DAPM (diffusion-based classification)

*DIAS (65 bands), example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.835 | 55% | 0.699 |
| GFNet | 0.938 | 1% | 0.862 |
| ViT | 0.937 | 0% | 0.868 |

<figure markdown="span">
  ![Figure 12](../../assets/dias/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.927 / 1.47 | 0.957 / 1.06 | 0.951 / 1.03 |
| RAPS | 0.936 / 1.66 | 0.957 / 1.06 | 0.951 / 1.03 |
| Class-conditional CP | 0.908 / 1.87 | 0.922 / 1.26 | 0.933 / 1.98 |
| Clustered CP | 0.928 / 1.69 | 0.944 / 1.10 | 0.934 / 1.24 |
| RC3P | 0.901 / 1.76 | 0.927 / 1.30 | 0.936 / 1.81 |

