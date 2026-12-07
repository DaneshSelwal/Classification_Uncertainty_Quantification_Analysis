# Spatially-aware conformal prediction (SACP)

*372-Band Hyperspectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.975 / 4.38 | 0.965 / 4.36 | 0.960 / 4.48 | 0.954 / 4.66 |
| GFNet | 0.955 / 6.48 | 0.959 / 4.46 | 0.954 / 3.66 | 0.948 / 3.00 |
| ViT | 0.941 / 1.17 | 0.941 / 1.13 | 0.933 / 1.10 | 0.930 / 1.08 |

<figure markdown="span">
  ![Figure 6](../../assets/372-band/fig06_sacp_windows.png)
  <figcaption markdown="span">**Figure 6.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

