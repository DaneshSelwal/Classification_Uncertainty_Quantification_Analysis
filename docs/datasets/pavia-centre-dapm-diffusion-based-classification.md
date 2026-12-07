# DAPM (diffusion-based classification)

*Pavia Centre, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [08 · DAPM training](hisar-3-08.md), [09 · DAPM uncertainty](hisar-3-09.md), [10 · Conformal prediction on DAPM](hisar-3-10.md).


DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. The *flip rate*, the share of samples that change the predicted class, measures uncertainty.

> **Note.** Stages 9–10 (DAPM uncertainty and DAPM conformal) were run in a later kernel with a retrained stage-0 baseline; that baseline's results are kept under `stage00_rerun/`.

<p class="table-caption" markdown="span">**Table 7.** DAPM on labelled pixels.</p>

| Backbone | Accuracy | Uncertain pixels | Mean class accuracy |
|---|---|---|---|
| AlexNet | 0.981 | 6% | 0.944 |
| GFNet | 0.989 | 1% | 0.969 |
| ViT | 0.991 | 0% | 0.974 |

<figure markdown="span">
  ![Figure 12](../../assets/pavia-centre/fig12_dapm_maps.png)
  <figcaption markdown="span">**Figure 12.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

Conformal prediction can also be applied to the DAPM probabilities:

<p class="table-caption" markdown="span">**Table 8.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.927 / 0.93 | 0.936 / 0.94 | 0.934 / 0.93 |
| RAPS | 0.941 / 1.01 | 0.943 / 0.96 | 0.945 / 0.96 |
| Class-conditional CP | 0.932 / 0.97 | 0.923 / 0.93 | 0.936 / 0.95 |
| Clustered CP | 0.932 / 0.94 | 0.935 / 0.94 | 0.935 / 0.94 |
| RC3P | 0.934 / 0.97 | 0.924 / 0.94 | 0.938 / 0.95 |

