# Conformal scores: LAC, APS, RAPS and SAPS

## The idea in plain words

The [conformal theorem](conformal.md) holds for *any* score, even a random one. The score decides something else: whether the
sets are small and whether they are large in the right places. A good score is low for the true class and high for all
others.

| Score | In words | Used in |
|---|---|---|
| LAC | how much probability the class is missing | 01 split, class-conditional, clustered, RC3P; 10 |
| APS | how much probability is ranked ahead of the class | 02 SACP |
| RAPS | APS plus a fine for deep ranks | 01, 10 ($\lambda=0.01$, $k_{\text{reg}}=1$); 07, 11 ($\lambda=0.05$, $k_{\text{reg}}=5$) |
| SAPS | only the top probability and the rank | 07, 11 ($\lambda=0.3$) |

**Symbols.** $p_{(1)}\ge p_{(2)}\ge\dots$ are the sorted probabilities, $r=r(x,y)$ is the rank of class $y$, and
$A_r=\sum_{j<r}p_{(j)}$ is the probability ranked ahead of rank $r$. $u\sim U(0,1)$ is drawn once per pixel and shared by all its
classes.

**Assumptions.** Those of the conformal theorem. The random $u$ is drawn independently of the labels, so $(X,u)$ can be treated
as the input and exchangeability is kept. All scores below therefore have the marginal guarantee $\ge 1-\alpha$, by the same
proof. What follows explains their *shape*.

## LAC: least ambiguous classifier

$$
s_{\text{LAC}}(x,y)=1-p_y(x),\qquad C(x)=\{\,y:p_y(x)\ge 1-\hat q\,\}.
$$

### Why this form: it gives the smallest sets

**Claim** (Sadinle, Lei and Wasserman, 2019 [8]). If $p=\pi$ (the model is exactly right), then among all set rules with
marginal coverage $1-\alpha$, thresholding the probability gives the smallest average set size.

**Derivation.** We want to minimise $E\lvert C(X)\rvert$ subject to $P(Y\in C(X))\ge1-\alpha$. Both are sums over classes:

$$
E\lvert C(X)\rvert=E\sum_y\mathbb 1[y\in C(X)],\qquad P(Y\in C(X))=E\sum_y\mathbb 1[y\in C(X)]\,\pi_y(X).
$$

Attach a price $\mu>0$ to coverage and minimise the combination

$$
E\sum_y \mathbb 1[y\in C(X)]\,\big(1-\mu\,\pi_y(X)\big)\;+\;\text{constant}.
$$

Each pixel and class can be decided alone. Including $y$ helps exactly when $1-\mu\pi_y(x)<0$, that is, when
$\pi_y(x)>1/\mu$. So the best rule is a single threshold on the probability, with $\mu$ chosen to reach the wanted coverage. Any
other rule with at least that coverage has a combination at least as large, hence a size at least as large. $\blacksquare$

This is the same argument as the Neyman–Pearson lemma: spend the coverage budget where each unit of size buys the most.

### A size limit you can check by hand

Every kept class has $p_y\ge1-\hat q$ and probabilities sum to one, so

$$
\lvert C(x)\rvert\le\Big\lfloor\frac{1}{1-\hat q}\Big\rfloor .
$$

With $\hat q=0.72$ no set can hold more than $\lfloor1/0.28\rfloor=3$ classes. If $p_{(1)}<1-\hat q$ the set is empty.

### When it fails

LAC saves size by giving up on hard pixels. One threshold serves the whole scene, so easy pixels are covered nearly always and
hard ones much less. The average is 95%, but it is not shared fairly.

## APS: adaptive prediction sets

$$
s_{\text{APS}}(x,y,u)=A_{r}+u\,p_{(r)},\qquad r=r(x,y).
$$

In words: walk down the ranking and add up probability until you reach class $y$; count a random part of $y$'s own share.

### Why this form: equal coverage on every pixel

**Claim** (Romano, Sesia and Candès, 2020 [5]). If $p=\pi$, then for every single $x$ the score of the true label is uniform on
$(0,1)$.

**Derivation.** Fix $x$. Place the sorted probabilities end to end on the interval $[0,1]$: class of rank $r$ owns the piece
$[A_r,\,A_r+\pi_{(r)}]$. The score picks the true class's piece, with probability $\pi_{(r)}$, and then a uniform point inside it. Take
$t$ inside piece $r$. The score is below $t$ if an earlier piece was picked, or if piece $r$ was picked and the point lies left of
$t$:

$$
P(S\le t\mid x)=\sum_{j<r}\pi_{(j)}+\pi_{(r)}\cdot\frac{t-A_r}{\pi_{(r)}}=A_r+(t-A_r)=t. \qquad\blacksquare
$$

So with a perfect model $\hat q\approx1-\alpha$, and *each* pixel, easy or hard, is covered with probability $1-\alpha$. Hard pixels
get longer sets instead of less coverage. With a real model, conformal calibration still guarantees the average, and the
pixel-by-pixel fairness holds only as far as the probabilities are right.

**Without $u$** the class of rank 1 would always have score $p_{(1)}$, and a very confident correct pixel would score close to 1, worse
than an unsure one. The random share removes this distortion.

### When it fails

The sum $A_r$ collects the small, badly estimated probabilities of the tail. Even a sure pixel can need several unlikely classes
to pass $\hat q$. With many classes, sets become long.

## RAPS: a fine for deep ranks

$$
s_{\text{RAPS}}(x,y,u)=A_{r}+u\,p_{(r)}+\lambda\,(r-k_{\text{reg}})^+ .
$$

This is the score of Angelopoulos et al. (2021) [6] as coded in notebooks 01 and 10, with $\lambda=0.01$ and $k_{\text{reg}}=1$.

**What the fine does.** APS scores never exceed 1, so on the way down the ranking the scores crowd together near 1 and one small rise
of $\hat q$ lets in many classes. The fine spreads the deep ranks out: rank 2 pays 0.01, rank 8 pays 0.07. The labels that need a deep
rank are few, so $\hat q$ barely moves, while the unlikely classes of *all* pixels are pushed over it.

**The sets are always the top of the ranking.** Moving down one rank changes the score by
$(1-u)\,p_{(r)}+u\,p_{(r+1)}+(\text{extra fine})\ge0$. Scores never decrease with rank, so a set is always "the top $m$ classes" for some
$m$, possibly $m=0$ when $u\,p_{(1)}>\hat q$.

### The variant inside Multi-CP

Notebooks 07 and 11 import the score functions of the Multi-CP authors' code. That version adds the fine to each probability first
and then randomises both. With $\lambda=0.05$ and $k_{\text{reg}}=5$:

$$
s(x,y,u)=\sum_{j<r}\Big(p_{(j)}+\lambda\,\mathbb 1[j>5]\Big)+(1-u)\Big(p_{(r)}+\lambda\,\mathbb 1[r>5]\Big).
$$

Two differences from notebook 01: ranks 1–5 pay no fine at all, and from rank 6 on, part of the fine is random. Since $1-u$ is also
uniform, writing $1-u$ for $u$ changes nothing. For Hisar-3 with 8 classes, only ranks 6, 7 and 8 are discouraged. The RAPS sets of
notebook 07 should therefore not be compared with those of notebook 01 as if they used the same score.

## SAPS: trust the ranking, not the numbers

$$
s_{\text{SAPS}}(x,y,u)=\begin{cases}u\,p_{(1)} & r=1\\[2pt] p_{(1)}+\lambda\,(r-2+u) & r\ge2\end{cases}
\qquad \lambda=0.3 .
$$

**Reasoning** (Huang et al., 2024 [11]). A network usually *orders* classes much better than it estimates their small probabilities.
SAPS keeps the one probability that is estimated from most evidence, the top one, and replaces the rest by the rank. After the
top class each further rank costs the same 0.3.

**When the top class alone passes.** Rank 2 scores at least $p_{(1)}$. So if $p_{(1)}>\hat q$, no second class can enter: confident
pixels get at most one class. In the imported code rank 1 uses its own random number, separate from the other ranks. The guarantee is unaffected,
because the score is still one fixed random recipe applied to every pixel.

## One pixel, four scores

Take $p=(0.60,\,0.30,\,0.06,\,0.04)$ and $u=0.5$.

| Rank | $p_{(r)}$ | LAC | APS | RAPS (01) | SAPS |
|---|---|---|---|---|---|
| 1 | 0.60 | 0.40 | 0.30 | 0.30 | 0.30 |
| 2 | 0.30 | 0.70 | 0.75 | 0.76 | 0.75 |
| 3 | 0.06 | 0.94 | 0.93 | 0.95 | 1.05 |
| 4 | 0.04 | 0.96 | 0.98 | 1.01 | 1.35 |

*Checks.* APS at rank 3: $0.60+0.30+0.5\times0.06=0.93$. RAPS adds $0.01\times2$. SAPS at rank 3: $0.60+0.3\times(3-2+0.5)=1.05$.

If each score had the threshold 0.94, LAC would keep ranks 1–3 (equality counts as inside), APS ranks 1–3, and RAPS and SAPS ranks 1–2.
In practice each score has its own threshold, because its own calibration scores are ranked. The comparison shows only how the scores
separate the classes: SAPS leaves the widest gap between ranks 2 and 3.

## How to read the result

Compare scores only at **equal coverage**: the score with the smaller average set is better. In Table 3 of the
[main study](../datasets/hisar-3-01.md), split CP (LAC) has smaller sets than RAPS for each backbone, at a coverage up to 0.003 lower.
That fits the theory: LAC is built for average size, APS and RAPS for fair coverage of hard pixels, which costs size.

*Code:* `raps_score_single` and `raps_set_single` (01, 10), `aps_score_map` (02), `compute_scores` from the Multi-CP repository
(07, 11). *Sources:* [5], [6], [8], [11], [13].
