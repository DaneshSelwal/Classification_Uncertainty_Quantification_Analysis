# 11 · Spatial Multi-CP (SCMCP)

*Hisar-3, main study*


Notebook: [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Spatial methods](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/spatial/) · [Multi-head prediction](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/multi-head/).*

## What this notebook does

**Spatial Multi-CP (SCMCP)** combines the two ideas that came before: the 7-head Bonferroni sets of `07` and the neighbourhood smoothing of `02`. Here the smoothing is applied to each head's **probabilities**, not to conformal scores. The scores and the 7-head joint set are then computed from the smoothed probabilities. Windows of 3×3, 5×5, 7×7 and 9×9 are compared, with both RAPS and SAPS.

## The maths

For each head $h$ and each pixel $(i, j)$:

$$
\tilde p^{(h)}(i,j) = \frac{(1-\lambda)\,p^{(h)}(i,j) + \lambda\,\overline{p}^{(h)}_{N_w}(i,j)}{\big\Vert(1-\lambda)\,p^{(h)}(i,j) + \lambda\,\overline{p}^{(h)}_{N_w}(i,j)\big\Vert_1}, \qquad \lambda = 0.5,
$$

where $\overline{p}^{(h)}_{N_w}$ is the mean probability vector of the pixel's neighbours in the $w \times w$ window. The whole scene is smoothed once, and calibration pixels, evaluation pixels and the map all read from this one smoothed scene. Averages of probability vectors already sum to 1, so dividing by the sum only removes rounding error.

The smoothed probabilities then go through notebook `07` unchanged: RAPS or SAPS scores, one threshold per head at level $\alpha/7$, and the intersection over the 7 heads. The Bonferroni argument still gives coverage of at least 95% if calibration and evaluation pixels are exchangeable.

## Worked example

Take $w = 3$, a pixel with 8 neighbours present, and one head:

* the pixel's own probabilities for (Class 4, Class 2, others): $(0.55, 0.40, 0.05)$;
* the neighbours' mean: $(0.85, 0.10, 0.05)$.

Then $\tilde p = 0.5 \times (0.55, 0.40, 0.05) + 0.5 \times (0.85, 0.10, 0.05) = (0.70, 0.25, 0.05)$. It already sums to 1, so the renormalisation changes nothing. Class 4's lead grows from 0.15 to 0.45, so this head's set is more likely to hold Class 4 alone. If the other six heads behave the same way, the joint set shrinks.

## SACP versus SCMCP

| | SACP (`02`) | SCMCP (`11`) |
|---|---|---|
| Model | single-head baseline | 7-head model from `06` |
| What is smoothed | APS conformal scores | softmax probabilities, then renormalised |
| Threshold | one, at $\alpha$ | one per head, at $\alpha/7$ |
| Final set | one set | intersection of 7 sets |

Smoothing in probability space keeps a valid probability vector for each head. The scores are computed afterwards, exactly as without smoothing.

The uncertain-pixel share is computed with the same 90th-percentile rule as in `07`, so the tie effect described there applies here as well.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 12.** Spatial Multi-CP on held-out pixels: coverage / average set size / uncertain scene pixels, per window size.</p>

| Backbone | Score | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|---|
| AlexNet | RAPS | 0.985 / 4.78 / 66% | 0.985 / 4.76 / 68% | 0.985 / 4.75 / 69% | 0.985 / 4.75 / 70% |
| AlexNet | SAPS | 0.987 / 4.81 / 24% | 0.987 / 4.75 / 22% | 0.987 / 4.70 / 20% | 0.987 / 4.64 / 19% |
| GFNet | RAPS | 0.984 / 3.12 / 16% | 0.983 / 3.09 / 17% | 0.983 / 3.07 / 18% | 0.983 / 3.06 / 18% |
| GFNet | SAPS | 0.990 / 3.83 / 29% | 0.989 / 3.76 / 29% | 0.988 / 3.71 / 29% | 0.988 / 3.65 / 28% |
| ViT | RAPS | 0.985 / 3.56 / 40% | 0.984 / 3.50 / 39% | 0.983 / 3.46 / 40% | 0.983 / 3.45 / 41% |
| ViT | SAPS | 0.990 / 4.02 / 27% | 0.988 / 3.93 / 26% | 0.985 / 3.81 / 25% | 0.984 / 3.73 / 24% |

