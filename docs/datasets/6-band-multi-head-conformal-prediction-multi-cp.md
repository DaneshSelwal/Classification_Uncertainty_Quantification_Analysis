# Multi-head conformal prediction (Multi-CP)

*6-Band Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [06 · Multi-head training](hisar-3-06.md), [07 · Multi-head conformal prediction (Multi-CP)](hisar-3-07.md), [11 · Spatial Multi-CP (SCMCP)](hisar-3-11.md).


Each backbone is retrained with several output heads. Every head produces a conformal set and the joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.

<p class="table-caption" markdown="span">**Table 5.** Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.980 | 5.41 | 39% |
| AlexNet | SAPS | 0.973 | 5.00 | 15% |
| GFNet | RAPS | 0.996 | 6.11 | 16% |
| GFNet | SAPS | 0.997 | 6.16 | 26% |
| ViT | RAPS | 0.984 | 5.43 | 41% |
| ViT | SAPS | 0.975 | 4.50 | 23% |

<figure markdown="span">
  ![Figure 8](../../assets/6-band/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 8.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 9](../../assets/6-band/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 9.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

