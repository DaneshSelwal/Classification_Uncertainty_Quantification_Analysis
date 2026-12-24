# 02 · Spatially-aware conformal prediction (SACP)

*Hisar-3, main study*


Notebook: [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Spatial methods](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/spatial/) · [Scores: APS](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/scores/).*

## What this notebook does

Split CP judges every pixel alone, but land cover comes in fields: a pixel's neighbours usually share its class. **Spatially-aware conformal prediction (SACP)** blends each pixel's conformal score with its neighbours' scores before thresholding. An isolated noisy pixel is then pulled toward its field's consensus. The notebook uses the baseline models and repeats the whole procedure for windows of 3×3, 5×5, 7×7 and 9×9 pixels.

## Step 1: an adaptive score for every pixel and class (APS)

The model is run on **every pixel of the scene**, not only the labelled ones. For each pixel, the classes are sorted by probability, and the APS score of a class is the probability mass ranked above it plus a random share of its own:

$$
S(x, y) = \sum_{j < r(y)} p_{(j)}(x) \;+\; u\,p_y(x), \qquad u \sim U(0,1).
$$

This is RAPS from notebook `01` without the rank penalty. A class the model ranks first scores low; a class behind a lot of probability mass scores high.

## Step 2: spatial smoothing

For each class channel, the score map is blended with the mean of the surrounding $w \times w$ window, excluding the centre pixel:

$$
\tilde S(i,j,y) = (1-\lambda)\,S(i,j,y) \;+\; \lambda\,\frac{1}{w^2-1}\sum_{(a,b) \in N_w(i,j)} S(a,b,y), \qquad \lambda = 0.5 .
$$

The smoothing is done once ($k = 1$). It uses predictions only, never labels, so calibration and evaluation pixels are treated identically and smoothing itself does not break the conformal guarantee.

## Step 3: calibrate and predict as usual

$$
\hat q = \tilde S_{(k)} \text{ over the calibration pixels' true labels}, \qquad C(i,j) = \lbrace\, y : \tilde S(i,j,y) \le \hat q \,\rbrace.
$$

## Worked example

Take a pixel at a field edge, with $w = 3$ and $\hat q = 0.88$. On its own, the model is unsure:

* $S(\text{Class 4}) = 0.30$ and $S(\text{Class 2}) = 0.92$.
* Its 8 neighbours lie inside the Class-4 field and are confident, with mean scores 0.10 for Class 4 and 0.97 for Class 2.

After smoothing:

* Class 4: $\tilde S = 0.5 \times 0.30 + 0.5 \times 0.10 = 0.20 \le 0.88$, kept.
* Class 2: $\tilde S = 0.5 \times 0.92 + 0.5 \times 0.97 = 0.945 > 0.88$, dropped.

The set is $\lbrace4\rbrace$, a single class, whereas the pixel on its own might have kept both.

The reverse also happens. A confident pixel surrounded by confused neighbours inherits some of their doubt. Smoothing therefore sharpens field interiors and widens sets along real boundaries.

## Choosing the window

Larger windows average more neighbours: sets shrink inside fields, but more of a field edge is mixed with the next field. The sweep over $w \in \lbrace3, 5, 7, 9\rbrace$ shows this trade-off. The run also records the threshold $\hat q$ for each window: for ViT it falls from 0.911 (3×3) to 0.851 (9×9), because smoothing lowers the scores of true classes.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.944 / 1.98 | 0.941 / 1.86 | 0.938 / 1.78 | 0.937 / 1.72 |
| GFNet | 0.947 / 1.16 | 0.949 / 1.14 | 0.949 / 1.12 | 0.948 / 1.11 |
| ViT | 0.951 / 1.14 | 0.952 / 1.12 | 0.952 / 1.10 | 0.952 / 1.09 |

<figure markdown="span">
  ![Figure 7](../../assets/hisar-3/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

