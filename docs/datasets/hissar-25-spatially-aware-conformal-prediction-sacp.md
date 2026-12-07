# Spatially-aware conformal prediction (SACP)

*Hissar-25, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [02 · Spatially-aware conformal prediction (SACP)](hisar-3-02.md).


SACP smooths each pixel's conformal score with its neighbours before forming the set, so that neighbouring pixels, which usually belong to the same field, support each other.

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.914 / 2.35 | 0.908 / 2.12 | 0.909 / 2.02 | 0.910 / 1.94 |
| GFNet | 0.933 / 1.36 | 0.933 / 1.30 | 0.936 / 1.26 | 0.938 / 1.24 |
| ViT | 0.939 / 1.56 | 0.940 / 1.58 | 0.942 / 1.60 | 0.942 / 1.60 |

<figure markdown="span">
  ![Figure 6](../../assets/hissar-25/fig06_sacp_windows.png)
  <figcaption markdown="span">**Figure 6.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

