# Spatially-aware conformal prediction (SACP)

*Indian Pines, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.959 / 7.18 | 0.952 / 7.05 | 0.946 / 7.05 | 0.911 / 6.12 |
| GFNet | 0.971 / 11.48 | 0.977 / 8.47 | 0.981 / 5.45 | 0.981 / 4.35 |
| ViT | 0.951 / 6.90 | 0.955 / 6.29 | 0.949 / 4.27 | 0.956 / 4.00 |

<figure markdown="span">
  ![Figure 7](../../assets/indian-pines/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

