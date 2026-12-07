# Spatially-aware conformal prediction (SACP)

*Pavia Centre, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.933 / 0.97 | 0.936 / 0.97 | 0.936 / 0.97 | 0.936 / 0.97 |
| GFNet | 0.938 / 0.95 | 0.938 / 0.95 | 0.939 / 0.95 | 0.939 / 0.95 |
| ViT | 0.939 / 0.95 | 0.941 / 0.95 | 0.941 / 0.95 | 0.941 / 0.95 |

<figure markdown="span">
  ![Figure 7](../../assets/pavia-centre/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

