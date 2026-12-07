# Multi-head conformal prediction (Multi-CP)

*Hissar-25, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [06 · Multi-head training](hisar-3-06.md), [07 · Multi-head conformal prediction (Multi-CP)](hisar-3-07.md), [11 · Spatial Multi-CP (SCMCP)](hisar-3-11.md).


Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.984 | 3.70 | 31% |
| AlexNet | SAPS | 0.974 | 3.56 | 21% |
| GFNet | RAPS | 0.966 | 3.05 | 23% |
| GFNet | SAPS | 0.959 | 3.29 | 28% |
| ViT | RAPS | 0.972 | 3.84 | 35% |
| ViT | SAPS | 0.976 | 4.32 | 14% |

<figure markdown="span">
  ![Figure 7](../../assets/hissar-25/fig07_multicp_maps.png)
  <figcaption markdown="span">**Figure 7.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 8](../../assets/hissar-25/fig08_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 8.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

