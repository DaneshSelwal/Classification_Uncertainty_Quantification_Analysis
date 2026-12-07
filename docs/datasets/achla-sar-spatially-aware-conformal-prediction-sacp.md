# Spatially-aware conformal prediction (SACP)

*Achla Multi-Temporal SAR, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.959 / 3.19 | 0.947 / 2.61 | 0.944 / 2.48 | 0.946 / 2.48 |
| GFNet | 0.965 / 4.98 | 0.967 / 3.91 | 0.967 / 3.05 | 0.968 / 2.98 |
| ViT | 0.979 / 8.24 | 0.980 / 7.89 | 0.976 / 6.81 | 0.968 / 5.05 |

<figure markdown="span">
  ![Figure 6](../../assets/achla-sar/fig06_sacp_windows.png)
  <figcaption markdown="span">**Figure 6.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

