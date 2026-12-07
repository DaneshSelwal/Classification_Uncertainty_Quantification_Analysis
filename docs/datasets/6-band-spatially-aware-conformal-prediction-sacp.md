# Spatially-aware conformal prediction (SACP)

*6-Band Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.964 / 2.68 | 0.965 / 2.87 | 0.972 / 3.04 | 0.969 / 3.08 |
| GFNet | 0.963 / 3.15 | 0.964 / 2.81 | 0.955 / 2.13 | 0.952 / 2.07 |
| ViT | 0.955 / 2.58 | 0.954 / 2.07 | 0.955 / 1.79 | 0.953 / 1.77 |

<figure markdown="span">
  ![Figure 7](../../assets/6-band/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

