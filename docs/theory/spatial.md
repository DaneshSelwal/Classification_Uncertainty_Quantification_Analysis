# Spatial methods: SACP and Spatial Multi-CP

## The idea in plain words

Land cover comes in fields. If a pixel looks like wheat but all its neighbours are clearly soil, the pixel is probably noisy. Spatial methods let
each pixel listen to its neighbours *before* the conformal threshold is set. Because calibration pixels are treated in the same way, the
threshold adjusts itself and the coverage promise is kept.

## Symbols

* $i$: a pixel position in the scene; $N_w(i)$: the other pixels in the $w\times w$ window around it, $w\in\{3,5,7,9\}$; $m=w^2-1$ is their number.
* $S(i,y)$: the APS score of class $y$ at pixel $i$ ([Scores](scores.md)); $\tilde S$: the smoothed score.
* $\lambda=0.5$: the weight of the neighbours.

## SACP: smoothing the scores

$$
\tilde S(i,y)=(1-\lambda)\,S(i,y)+\frac{\lambda}{m}\sum_{j\in N_w(i)}S(j,y),\qquad
\hat q=\tilde S_{(k)}\text{ over calibration pixels},\qquad C(i)=\{\,y:\tilde S(i,y)\le\hat q\,\}.
$$

Note what is averaged: the neighbours' scores **for the same candidate class** $y$. If $y$ is wheat, we ask how badly wheat fits each neighbour. No
neighbour's true label is ever used.

### Why the guarantee survives

**Assumptions.** The network and the whole image are fixed. Given these, the labelled held-out pixels are exchangeable: which of them serve for calibration and which
for testing is a matter of chance.

**Step 1.** Given the image, the network and the random numbers $u$, the full table $\tilde S(i,y)$ is fixed. It can be computed before any
held-out label is seen.

**Step 2.** The score of a held-out pixel is $\tilde S(i,Y_i)$: one fixed function $g(i,y)=\tilde S(i,y)$ applied to the pair (position, label). Calibration and test pixels use the same $g$.

**Step 3.** Exchangeable pairs passed through one function stay exchangeable, and the [rank argument](conformal.md) gives coverage $\ge1-\alpha$. $\blacksquare$

It does not matter that $\tilde S$ at a calibration pixel uses the *image* at a test pixel. What must not happen is that labels leak or that the two groups are smoothed differently.
In version 1 they were (fix H10 in the [corrections](../fixes.md)); now one smoothed map of the full scene serves calibration, evaluation and the figures.
Liu et al. (2024) [12] prove the result by induction over repeated smoothing; the code smooths once.

### Why the sets get smaller

Write the score of the true class as signal plus noise, $S(j,y)=\mu+\eta_j$, for pixels of one field, with independent noise of variance $\sigma^2$. Then

$$
\operatorname{Var}\big(\tilde S\big)=(1-\lambda)^2\sigma^2+\lambda^2\,\frac{\sigma^2}{m}=\sigma^2\Big(\frac14+\frac1{4m}\Big)\quad\text{for }\lambda=\tfrac12 .
$$

| Window | Neighbours $m$ | Variance | Standard deviation |
|---|---|---|---|
| 3×3 | 8 | $0.281\,\sigma^2$ | $0.530\,\sigma$ |
| 5×5 | 24 | $0.260\,\sigma^2$ | $0.510\,\sigma$ |
| 7×7 | 48 | $0.255\,\sigma^2$ | $0.505\,\sigma$ |
| 9×9 | 80 | $0.253\,\sigma^2$ | $0.503\,\sigma$ |

The true classes' scores become less scattered, so their 95% point $\hat q$ moves down, and wrong classes, whose scores are high across the whole field, fall
outside. Two lessons follow. Nearly all the noise reduction comes with the first, 3×3 window. And the pixel's own half of the weight sets a floor of
$0.5\,\sigma$ that no window can beat. Larger windows help further only because real noise is *not* independent between close neighbours.

Part of the noise is the random $u$ of APS itself. It is independent from pixel to pixel, so averaging removes it well.

### Worked example

A pixel at a field edge, $w=3$, $\hat q=0.88$. Its own scores are 0.30 for class 4 and 0.92 for class 2. Neighbours' means are 0.10 and 0.97.

* Class 4: $0.5\times0.30+0.5\times0.10=0.20\le0.88$, kept.
* Class 2: $0.5\times0.92+0.5\times0.97=0.945>0.88$, dropped. The set is $\{4\}$.

Now let half the neighbours belong to a different field, where class 4 scores 0.98. Class 4's neighbour mean becomes $0.5\times0.10+0.5\times0.98=0.54$ and its score
$0.5\times0.30+0.5\times0.54=0.42$. It is still kept, but it moved towards rejection. A one-pixel-wide road, with *all* neighbours elsewhere, gets
$0.15+0.49=0.64$. Small objects are the losers of smoothing.

### Where the code differs from the paper

Liu et al. leave training pixels out of the neighbourhood. The code averages over **all** neighbours. Networks fit their training pixels
better, so a held-out pixel near a training block borrows scores that are too good. Calibration and evaluation pixels are affected in the same way, so step 2
still holds. At the scene border the code repeats the edge pixels.

## Spatial Multi-CP: smoothing the probabilities

Notebook 11 smooths each head's probabilities and then runs [Multi-CP](multi-head.md) unchanged:

$$
\tilde p^{(h)}(i)=(1-\lambda)\,p^{(h)}(i)+\frac{\lambda}{m}\sum_{j\in N_w(i)}p^{(h)}(j) .
$$

**This is still a probability vector.** Its entries are averages of non-negative numbers, and they add up to $(1-\lambda)\cdot1+\lambda\cdot1=1$. The code also divides by the sum. In exact
arithmetic that division does nothing; it only removes rounding error. At the border, the mean runs over the neighbours that exist.

**The guarantee** combines two proofs. The smoothed probabilities form one fixed map of the scene, so steps 1–3 above give each head coverage $1-\alpha/7$, and the union
bound gives the joint 95%.

**Scores or probabilities?** Averaging probabilities changes their order and so the ranks; APS then sees a new, smoother classifier. Averaging scores keeps each pixel's
own ranking and mixes the verdicts. Neither is better in theory.

*Example.* A pixel has $(0.55,\,0.40,\,0.05)$ and its neighbours average $(0.85,\,0.10,\,0.05)$. The result is $(0.70,\,0.25,\,0.05)$. The lead of the first class grows from 0.15 to 0.45.

## How to read the results

Table 4 of the [main study](../datasets/hisar-3-02.md) shows SACP sets shrinking with the window for all backbones, for example from 1.98 to 1.72 for AlexNet. But look at coverage too:
AlexNet's falls from 0.944 to 0.937 while GFNet and ViT stay near 0.95. Smaller sets at lower coverage are not a clean gain. The theorem cannot explain a drop: if its assumptions
held, coverage would stay at 0.95 for every window. The drop is a sign that exchangeability between calibration and evaluation blocks is only approximate here
([why](conformal.md#the-weak-point-pixels-are-not-independent)).

Because the sets are smoother in space, the maps look cleaner. A cleaner map is not by itself a more accurate one.

## When it fails

* Fields narrower than the window, roads, canals and single trees.
* Borders between fields: both sides inherit doubt.
* A model that is wrong over a whole field: all neighbours agree on the mistake, and smoothing makes it look certain.
* Very different scenes for calibration and use, as for all conformal methods.

*Code:* `aps_score_map`, `_neighbour_mean`, `build_sacp_outputs_for_model` (02); `build_spatially_smoothed_probs` (11). *Sources:* [5], [12], [13].
