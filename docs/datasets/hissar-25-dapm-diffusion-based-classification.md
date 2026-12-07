# DAPM (diffusion-based classification)

*Hissar-25, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.802 | 24% | 0.605 |
| GFNet | 0.865 | 1% | 0.779 |
| ViT | 0.821 | 36% | 0.659 |

<figure markdown="span">
  ![Figure 11](../../assets/hissar-25/fig11_dapm_maps.png)
  <figcaption markdown="span">**Figure 11.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.918 / 2.19 | 0.946 / 1.88 | 0.945 / 2.21 |
| RAPS | 0.923 / 2.40 | 0.928 / 1.49 | 0.942 / 2.24 |
| Class-conditional CP | 0.915 / 2.93 | 0.940 / 2.44 | 0.922 / 2.29 |
| Clustered CP | 0.931 / 2.43 | 0.951 / 2.13 | 0.925 / 1.95 |
| RC3P | 0.918 / 2.54 | 0.941 / 2.47 | 0.924 / 2.02 |

