# DAPM (diffusion-based classification)

*ETM 108 Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.741 | 21% | 0.534 |
| GFNet | 0.861 | 5% | 0.723 |
| ViT | 0.854 | 2% | 0.680 |

<figure markdown="span">
  ![Figure 12](../../assets/etm-108/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.931 / 2.43 | 0.971 / 2.65 | 0.983 / 5.15 |
| RAPS | 0.941 / 3.26 | 0.963 / 2.51 | 0.962 / 4.81 |
| Class-conditional CP | 0.934 / 2.77 | 0.957 / 2.50 | 0.963 / 3.99 |
| Clustered CP | 0.929 / 3.01 | 0.952 / 2.54 | 0.963 / 3.93 |
| RC3P | 0.927 / 2.55 | 0.959 / 2.12 | 0.963 / 3.85 |

