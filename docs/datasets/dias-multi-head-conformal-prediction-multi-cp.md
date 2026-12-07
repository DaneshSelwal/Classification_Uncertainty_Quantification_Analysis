# Multi-head conformal prediction (Multi-CP)

*DIAS (65 bands), example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [06 · Multi-head training](hisar-3-06.md), [07 · Multi-head conformal prediction (Multi-CP)](hisar-3-07.md), [11 · Spatial Multi-CP (SCMCP)](hisar-3-11.md).


Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 3.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.960 | 4.71 | 15% |
| AlexNet | SAPS | 0.960 | 4.35 | 22% |
| GFNet | RAPS | 0.988 | 4.67 | 83% |
| GFNet | SAPS | 0.982 | 4.12 | 29% |
| ViT | RAPS | 0.982 | 3.46 | 64% |
| ViT | SAPS | 0.984 | 4.20 | 19% |

<figure markdown="span">
  ![Figure 4](../../assets/dias/fig04_multicp_maps.png)
  <figcaption markdown="span">**Figure 4.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 5](../../assets/dias/fig05_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 5.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

