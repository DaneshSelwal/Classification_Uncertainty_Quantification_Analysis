# 07 · Multi-head conformal prediction (Multi-CP)

*Hisar-3, main study*


Notebook: [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Multi-head prediction](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/multi-head/) · [Scores: RAPS and SAPS](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/scores/).*

## What this notebook does

It applies conformal prediction to the 7-head models from `06`. Each head gives its own conformal set, and the final set keeps only the classes that **every** head accepts. Two score functions are compared, RAPS and SAPS.

## The joint set and the Bonferroni correction

If each of 7 heads were calibrated at $\alpha = 0.05$, each would miss the true class 5% of the time, and the intersection could miss it up to $7 \times 5\% = 35\%$ of the time. To keep the joint guarantee, each head is calibrated at $\alpha / K$:

$$
\hat q_h = \text{conformal quantile of head } h\text{'s calibration scores at level } \alpha/7 = 0.00714,
$$

$$
C(x) = \bigcap_{h=1}^{7} \lbrace\, y : s_h(x,y) \le \hat q_h \,\rbrace.
$$

The union bound then gives

$$
\Pr\big(y \notin C(x)\big) \;\le\; \sum_{h=1}^7 \Pr\big(y \notin C_h(x)\big) \;\le\; 7 \cdot \frac{\alpha}{7} = \alpha .
$$

So the joint set covers the true class at least 95% of the time.

*Worked example.* 5% of the 62,188 calibration pixels (3,109) are set aside, which leaves $n = 59{,}079$ for calibration. Each head's threshold is the $\lceil 59{,}080 \times (1 - 0.05/7) \rceil = 58{,}658$-th smallest of its scores, i.e. the 99.29th percentile instead of the 95th. Each head's set is wider than a 95% set would be. The intersection then removes classes that any head rejects.

## Score functions

* **RAPS**: the probability mass above the class, a randomised share of its own probability, and a rank penalty. The Multi-CP code uses other constants than notebook `01`: $\lambda = 0.05$ and $k_{\text{reg}} = 5$, so only ranks 6 and deeper are penalised.
* **SAPS** (sorted adaptive prediction sets) keeps only the top probability and replaces the rest by a rank term:

    $$
    s(x,y,u) = \begin{cases} u \cdot p_{(1)}(x) & r(y) = 1 \\ p_{(1)}(x) + \lambda\,\big(r(y) - 2 + u\big) & r(y) \ge 2 \end{cases}
    $$

    This is the definition of Huang et al. (2024), here with $\lambda = 0.3$; the notebook computes it with the Multi-CP reference code it imports. Because SAPS ignores the exact values of the lower probabilities, which are often poorly calibrated, its sets depend more on rank.

Scores are rounded to 4 decimals before calibration, following the Multi-CP reference implementation that the notebook imports.

## The coverage–size trade-off

Calibrating each head at 99.3% instead of 95% is conservative. Coverage typically ends near 0.985–0.99 instead of 0.95, and the sets are larger than single-head split CP. That is the price of the joint guarantee across 7 heads. The notebook also sweeps $K = 1,\dots,7$ to show how coverage and set size change as heads are added.

## The uncertainty map

Every pixel of the scene gets a joint set. A pixel is marked uncertain if its set size is at or above the 90th percentile of set sizes over the scene. Many pixels share the same integer set size, so when the 90th percentile equals a common size, far more than 10% of pixels can be marked. This is why the uncertain shares in the table vary so much (16%–65%).

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 8.** Multi-CP (7 heads, Bonferroni) on held-out pixels; the last column is the share of scene pixels marked uncertain by the 90th-percentile rule.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.985 | 4.80 | 65% |
| AlexNet | SAPS | 0.987 | 4.88 | 25% |
| GFNet | RAPS | 0.985 | 3.16 | 16% |
| GFNet | SAPS | 0.991 | 3.91 | 29% |
| ViT | RAPS | 0.988 | 3.69 | 43% |
| ViT | SAPS | 0.991 | 4.16 | 29% |

<figure markdown="span">
  ![Figure 9](../../assets/hisar-3/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 9.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 10](../../assets/hisar-3/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 10.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

