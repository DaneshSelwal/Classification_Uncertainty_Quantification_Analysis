# DAPM (diffusion-based classification)

*372-Band Hyperspectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.540 | 91% | 0.339 |
| GFNet | 0.873 | 63% | 0.790 |
| ViT | 0.901 | 36% | 0.848 |

<figure markdown="span">
  ![Figure 11](../../assets/372-band/fig11_dapm_maps.png)
  <figcaption markdown="span">**Figure 11.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.956 / 3.79 | 0.961 / 1.27 | 0.920 / 1.31 |
| RAPS | 0.965 / 4.57 | 0.947 / 1.39 | 0.911 / 1.44 |
| Class-conditional CP | 0.856 / 2.87 | 0.894 / 1.39 | 0.904 / 2.63 |
| Clustered CP | 0.925 / 3.71 | 0.924 / 1.37 | 0.922 / 2.37 |
| RC3P | 0.861 / 2.92 | 0.900 / 1.41 | 0.898 / 2.60 |

