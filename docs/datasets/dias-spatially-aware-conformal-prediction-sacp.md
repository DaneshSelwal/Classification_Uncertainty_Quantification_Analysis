# Spatially-aware conformal prediction (SACP)

*DIAS (65 bands), example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.971 / 2.91 | 0.969 / 2.92 | 0.963 / 2.89 | 0.961 / 2.82 |
| GFNet | 0.959 / 1.06 | 0.957 / 1.04 | 0.960 / 1.04 | 0.959 / 1.04 |
| ViT | 0.950 / 1.03 | 0.949 / 1.02 | 0.948 / 1.02 | 0.948 / 1.02 |

<figure markdown="span">
  ![Figure 7](../../assets/dias/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

