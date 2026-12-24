# Multi-head conformal prediction (Multi-CP)

## The idea in plain words

Ask seven judges instead of one. Each gives a list of classes it cannot rule out, and only classes on *every* list survive. A wrong class
has to fool all seven. The danger is that the true class is lost as soon as *one* judge drops it. The cure is to make each judge
seven times more careful.

## Symbols

* $K=7$: the number of heads. All share one backbone; each has its own softmax layer.
* $p^{(h)}(x)$: the probabilities of head $h$; $s_h(x,y)$: its score, RAPS or SAPS ([Scores](scores.md)).
* $\hat q_h$: the threshold of head $h$; $C_h(x)$: its set; $C(x)$: the joint set.

## The method in the code

$$
\hat q_h=\text{the }\Big\lceil(n+1)\Big(1-\frac{\alpha}{K}\Big)\Big\rceil\text{-th smallest of }\{s_h(X_i,Y_i)\}_{i=1}^n,\qquad
C(x)=\bigcap_{h=1}^{K}\{\,y:s_h(x,y)\le\hat q_h\,\}.
$$

## Proof of the joint guarantee

**Assumption.** Calibration pixels and the test pixel are exchangeable, and the heads were trained on other pixels. *Nothing* is assumed
about how the heads relate to each other.

**Step 1.** By the [conformal theorem](conformal.md), each head alone misses the true class with probability at most $\alpha/K$.

**Step 2.** The joint set misses it if at least one head does. The probability of "at least one" is at most the sum of the probabilities
(the union bound, here called the Bonferroni correction):

$$
P\big(Y\notin C(X)\big)=P\Big(\bigcup_{h}\{Y\notin C_h(X)\}\Big)\le\sum_{h=1}^{K}P\big(Y\notin C_h(X)\big)\le K\cdot\frac{\alpha}{K}=\alpha .\qquad\blacksquare
$$

**Why the correction is needed.** With each head at the full $\alpha=0.05$, the same sum gives only "misses at most 35%". Version 1 of this project
had that error; it is fix H11 in the [corrections](../fixes.md).

## How much is lost: the role of dependence

The union bound is exact only if two heads never miss the same pixel. The real miss rate lies between two limits:

$$
\max_h P(\text{head } h \text{ misses})\;\le\;P(\text{joint miss})\;\le\;\sum_h P(\text{head } h\text{ misses}) .
$$

With each head missing exactly $\alpha/K=0.00714$ of the pixels:

| How the heads relate | Joint coverage |
|---|---|
| never miss together (worst case) | $1-7\times0.00714=0.950$ |
| independent | $(1-0.00714)^7=0.951$ |
| always miss together | $1-0.00714=0.993$ |

In Table 8 of the [main study](../datasets/hisar-3-07.md) the coverage is between 0.985 and 0.991. That is close to the last row. It tells us something
about the models: the seven heads mostly fail on the *same* pixels, which is what one expects from heads that read identical features.
Their agreement is weak evidence, and the correction for seven separate chances to fail is mostly unused. That is why the sets are large.

## Worked example

Three heads, $\alpha=0.10$, so each head works at $0.10/3=0.0333$. With $n=99$ calibration pixels the position is
$\lceil100\times0.9667\rceil=97$. Suppose the thresholds are $\hat q=(0.93,\,0.95,\,0.90)$ and a pixel has these scores:

| Class | Head 1 | Head 2 | Head 3 | On every list? |
|---|---|---|---|---|
| 1 | 0.35 | 0.40 | 0.30 | yes |
| 2 | 0.88 | 0.91 | 0.89 | yes |
| 3 | 0.92 | 0.97 | 0.85 | no, head 2 rejects it |
| 4 | 0.99 | 0.98 | 0.99 | no |

The joint set is $\{1,2\}$. Head 1 alone would have kept class 3.

**In the study.** 5% of the 62,188 calibration pixels (3,109) are set aside, leaving $n=59{,}079$. The position is
$\lceil59{,}080\times(1-0.05/7)\rceil=58{,}658$. A threshold this strict needs at least $\lceil7/0.05\rceil-1=139$ calibration pixels to be finite; with fewer,
every set is full.

## Where the code differs from the paper

Tawachi and Laufer-Goldshtein (2025) [13] do **not** intersect sets. They treat the $K$ scores as one point in $K$ dimensions:

1. Part of the calibration data, $\mathcal D_{\text{cells}}$, is used to cut the score space into cells, one around each of its points.
2. Cells are ranked by how many false labels fall in them for each true label.
3. On the rest of the data, the best-ranked cells are added until $\lceil(1-\alpha)(r+1)\rceil$ of its $r$ pixels are covered.

*Proof idea (their Proposition 2).* The rank of the cell that contains a label's scores is itself a one-dimensional score, fixed before the second
part of the data is used. The ordinary conformal theorem then applies at the full level $\alpha$, with no division by $K$.

The code keeps the paper's scores and its data split, but uses a **rectangular** region (every score below its own threshold) made valid by
Bonferroni. The 5% set aside corresponds to $\mathcal D_{\text{cells}}$ and is not used for selection. Two consequences:

* The guarantee is just as valid, but the sets are larger than a well-fitted region could give. The results describe the intersection rule, not the
  published method.
* The paper trains the heads with an extra term that pushes them apart (cosine similarity). Notebook 06 trains them with cross-entropy alone, so
  they differ only through their random start.

The scores are also rounded to four decimals. Rounding is a fixed function of the score, and ties count as inside, so coverage is not harmed.

## The uncertainty map

A pixel is marked uncertain when its joint set size is at or above the 90th percentile of all set sizes in the scene. Set sizes are whole numbers,
so many pixels sit exactly on that value and are all marked. The marked share can therefore be far above 10%, as the table shows. Read the map as "the largest
sets in this scene", not as a 10% share, and do not compare the shares between models.

## When it fails

* The heads are near copies: the correction costs a lot and the intersection brings little.
* One poor head: it can remove a true class that six good heads keep, and its high threshold does not help the others.
* More heads are not free. The notebook's sweep from 1 to 7 recalibrates at $\alpha/K$ for each $K$, so each curve point is valid by itself; choosing the best $K$
  on the evaluation pixels would not be.

*Code:* `main_algo`, `compute_head_sweep` in `multi_cp/model_uncertainty_multicp.ipynb`. *Sources:* [11], [13].
