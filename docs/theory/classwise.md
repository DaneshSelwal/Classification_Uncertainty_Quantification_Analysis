# Class-wise coverage: class-conditional, clustered and RC3P

## The idea in plain words

"95% of pixels are covered" can hide "60% of the rare class is covered". If a class makes up 1% of the scene, it can be missed
every single time and the average falls by only one point. The methods here ask for the promise *inside each class*:

$$
P\big(Y\in C(X)\mid Y=c\big)\ge 1-\alpha\qquad\text{for every class } c. \tag{1}
$$

This is stronger than the average promise. Averaging (1) over the classes gives it back:
$P(Y\in C(X))=\sum_c P(Y=c)\,P(Y\in C(X)\mid Y=c)\ge1-\alpha$.

**Symbols.** $\mathcal I_c$ is the set of calibration pixels whose true class is $c$ and $n_c$ is their number. All methods on this page
use the LAC score $s(x,y)=1-p_y(x)$.

## Class-conditional conformal prediction

### The method

Run conformal prediction once per class, using only that class's pixels:

$$
\hat q_c=\text{the }\big\lceil(n_c+1)(1-\alpha)\big\rceil\text{-th smallest of }\{s(X_i,c):i\in\mathcal I_c\},
\qquad C(x)=\{\,c:s(x,c)\le\hat q_c\,\}.
$$

### Proof of the guarantee

**Assumption.** Within each class, the calibration pixels and the test pixel are exchangeable.

Suppose the test pixel's true class is $c$. It is covered exactly when $s(X_{n+1},c)\le\hat q_c$. Its score is exchangeable with
the $n_c$ scores in $\mathcal I_c$, so the [rank argument](conformal.md) applies word for word with $n_c$ in place of $n$. This
holds for each $c$, which is (1). $\blacksquare$ (Vovk, 2012 [7].)

A test pixel is checked against a *different* threshold for each class. That is allowed: only the test at the true class matters
for coverage, and that one is calibrated on the right group.

### The price

Hard classes have high scores, so a high $\hat q_c$, so a low bar: they are added to many pixels that do not belong to them.
The cost is also statistical. The threshold rests on $n_c$ pixels, and when $n_c<19$ (at $\alpha=0.05$) it is $+\infty$: the class
is then in every set.

*Example.* Class A has $n_A=999$ calibration pixels: position $\lceil1000\times0.95\rceil=950$. Say $\hat q_A=0.40$; A is kept when $p_A\ge0.60$.
Class B is hard, with $n_B=39$: position $\lceil40\times0.95\rceil=38$ of 39, the second largest score. Say $\hat q_B=0.93$; B is kept
when $p_B\ge0.07$. A pixel with $p_A=0.90$, $p_B=0.08$ gets the set $\{A,B\}$, although the model is nearly sure. Class B is protected, at the
cost of doubt elsewhere.

## Clustered conformal prediction

### The idea

Rare classes have too few pixels, and one threshold for all is unfair. The compromise is to share a threshold among classes that
behave alike.

### The method in the code

1. Split the calibration pixels at random into halves $\mathcal D_1$ and $\mathcal D_2$.
2. On $\mathcal D_1$, compute each class's average feature vector from the layer before the output (for DAPM, the latent mean).
   A class absent from $\mathcal D_1$ receives the overall mean.
3. Group the $C$ class vectors into $\min(4,C)$ clusters with k-means. Write $h(c)$ for the cluster of class $c$.
4. On $\mathcal D_2$, compute one threshold per cluster from all pixels whose class lies in it, and set $\hat q_c=\hat q_{h(c)}$.

### Proof 1: coverage within each cluster

$\mathcal D_1$ is used only to build $h$. Given $\mathcal D_1$, the map $h$ is fixed, and the pixels of $\mathcal D_2$ whose class lies in
cluster $m$ are exchangeable with a test pixel whose class lies in $m$. The rank argument gives

$$
P\big(Y\in C(X)\mid h(Y)=m\big)\ge1-\alpha .\qquad\blacksquare
$$

This is why the halves must be separate. If the same pixels chose the clusters and set the thresholds, $h$ would depend on the
calibration scores and the symmetry would be lost.

### Proof 2: how close this comes to per-class coverage

Let $F_c$ be the distribution function of the scores of class $c$, and suppose any two classes in a cluster satisfy
$\sup_t\lvert F_c(t)-F_{c'}(t)\rvert\le\epsilon$. The cluster's distribution is a weighted average, $F_m=\sum_{c'}w_{c'}F_{c'}$, so for every $t$

$$
F_c(t)\;\ge\;\sum_{c'}w_{c'}\big(F_{c'}(t)-\epsilon\big)=F_m(t)-\epsilon .
$$

Put $t=\hat q_m$, which does not depend on the test pixel, and average over calibration sets. Since the average of $F_m(\hat q_m)$ is at least $1-\alpha$,

$$
P\big(Y\in C(X)\mid Y=c\big)\ge1-\alpha-\epsilon .\qquad\blacksquare
$$

This is Proposition 3 of Ding et al. (2023) [9]. The more alike the classes in a cluster, the closer to a true per-class guarantee.

### Where the code differs from the paper

Ding et al. cluster classes by the *quantiles of their scores*, which is the very quantity $\epsilon$ measures, and they give very rare
classes the threshold of ordinary split CP. The code clusters by mean *features*. Classes that look alike to the network need not have
similar score distributions, so $\epsilon$ may be larger. Proof 1 is unaffected; proof 2 holds but with an unknown $\epsilon$. With 8 classes
and 4 clusters, some clusters hold a single class and behave like class-conditional CP on half the data.

*Example.* Two classes in a cluster have per-class coverage at the shared threshold of 0.97 and 0.91, with 70% and 30% of the cluster's pixels.
The cluster is covered at $0.7\times0.97+0.3\times0.91=0.952$. The cluster's promise is kept while the second class is below 95%.

## RC3P: rank-calibrated class-conditional prediction

### The idea

Class-conditional CP adds a hard class to a pixel even when the network ranks it seventh. If the network almost always puts the true class
in its top 2, ranks beyond 2 can be cut off at little cost. RC3P spends a small part of the miss budget on the cut and the rest on the threshold.

### Symbols

* $\epsilon_c(k)=P\big(r(X,c)>k\mid Y=c\big)$: the top-$k$ error of class $c$. It falls as $k$ grows, and $\epsilon_c(C)=0$.
* $k_c$: the rank limit for class $c$; $\alpha_c$: the miss rate left for the threshold.

### Derivation and proof, as coded

A true pixel of class $c$ is kept if its rank is at most $k_c$ *and* its score is at most $\hat q_c$. The code computes $\hat q_c$ from the
class-$c$ calibration pixels that already pass the rank limit, at miss rate $\alpha_c=\alpha'-\epsilon_c(k_c)$. Multiply the two probabilities:

$$
\begin{aligned}
P(\text{kept}\mid Y=c)&=P(r\le k_c\mid Y=c)\;\cdot\;P(s\le\hat q_c\mid r\le k_c,\,Y=c)\\
&\ge\big(1-\epsilon_c(k_c)\big)\,\big(1-\alpha_c\big)\\
&=1-\epsilon_c(k_c)-\alpha_c+\epsilon_c(k_c)\,\alpha_c\\
&\ge1-\epsilon_c(k_c)-\alpha_c \;=\;1-\alpha' .\qquad\blacksquare
\end{aligned}
$$

The second factor is the rank argument applied to pixels that pass the limit. The proof treats $\epsilon_c$ and $k_c$ as known in advance.

Shi et al. (2024, Theorem 4.1) [10] reach the same bound differently. They take the quantile over *all* pixels of the class and subtract the
probability of a deep rank: $P(s\le\hat q_c,\,r\le k_c)\ge P(s\le\hat q_c)-P(r>k_c)\ge(1-\alpha_c)-\epsilon_c(k_c)$. Both routes are valid.

### The safety margin

$\epsilon_c(k)$ is estimated from the calibration pixels, with an error of order $1/\sqrt{n_c}$. The code therefore aims slightly higher than 95%:

$$
\alpha'=\alpha-\frac{0.1}{\sqrt{n/C}} .
$$

For Hisar-3, $\alpha'=0.05-0.1/\sqrt{62188/8}=0.0489$. This is a practical margin of the right order, not a proven bound, and it uses the average
class size $n/C$ instead of each $n_c$. Rare classes get less margin than their own size would call for.

### The search

The smallest admissible limit is $k_c^{\min}=\min\{k:\epsilon_c(k)<\alpha'\}$. The code also tries looser limits, from $k_c^{\min}$ (weight 0) to $C$
(weight 1), moving all classes together, and keeps the choice with the smallest average set on the calibration pixels. At weight 1 the
method is class-conditional CP at level $\alpha'$, so RC3P can always fall back on it.

### Worked example

Class $c$ has top-1 error 0.12, top-2 error 0.02 and top-3 error 0; take $\alpha'=0.05$.

* $k=1$ is not allowed, because $0.12>0.05$. The smallest admissible limit is $k_c=2$.
* The threshold then uses $\alpha_c=0.05-0.02=0.03$.
* Guaranteed coverage: $0.98\times0.97=0.9506\ge0.95$.

A pixel where class $c$ has probability 0.06 but rank 5 is now excluded, however lenient the threshold is.

### When it fails

* The limits, the margin and the search all use the *same* calibration pixels as the threshold. This reuse breaks the "fixed in advance"
  condition of the proof. With thousands of pixels per class the effect is small; with dozens it need not be.
* If the average class has four pixels or fewer, $\alpha'\le0$, every threshold is infinite and every set is full.
* A model with poor ranking has large $k_c^{\min}$, and nothing is gained.

## How to read the results

Look at two things together: the lowest class coverage, and the average set size. In Table 3 of the
[main study](../datasets/hisar-3-01.md), class-conditional CP has the largest sets for GFNet and ViT (1.83 and 2.53, against 1.20 and 1.16 for split CP).
That is the price of protecting hard classes, not a defect. RC3P brings the sizes down to 1.60 and 2.38 at about the same overall coverage.

Per-class coverage is itself noisy. With 901 evaluation pixels, the smallest class of Hisar-3, the sampling error alone is
$\sqrt{0.05\times0.95/901}=0.007$, and more once pixels in a block are alike.

*Code:* `build_classconditional_outputs_for_model`, `build_clustered_outputs_for_model`, `compute_rc3p_qhats_and_sets`.
*Sources:* [7], [9], [10].
