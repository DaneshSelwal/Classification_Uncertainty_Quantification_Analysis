# DAPM (diffusion-based classification)

*6-Band Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 6.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.750 | 7% | 0.583 |
| GFNet | 0.843 | 2% | 0.685 |
| ViT | 0.835 | 2% | 0.680 |

<figure markdown="span">
  ![Figure 12](../../assets/6-band/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 7.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.962 / 2.95 | 0.975 / 2.52 | 0.953 / 2.37 |
| RAPS | 0.945 / 3.55 | 0.962 / 2.78 | 0.958 / 3.26 |
| Class-conditional CP | 0.948 / 2.83 | 0.972 / 2.75 | 0.931 / 2.33 |
| Clustered CP | 0.945 / 3.25 | 0.976 / 2.54 | 0.929 / 2.58 |
| RC3P | 0.944 / 2.61 | 0.977 / 2.79 | 0.934 / 2.09 |

