# Spatially-aware conformal prediction (SACP)

*ETM 108 Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.951 / 2.64 | 0.945 / 2.41 | 0.937 / 2.37 | 0.935 / 2.30 |
| GFNet | 0.965 / 1.63 | 0.959 / 1.37 | 0.958 / 1.35 | 0.960 / 1.38 |
| ViT | 0.970 / 4.35 | 0.959 / 3.71 | 0.957 / 3.45 | 0.958 / 2.96 |

<figure markdown="span">
  ![Figure 7](../../assets/etm-108/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

