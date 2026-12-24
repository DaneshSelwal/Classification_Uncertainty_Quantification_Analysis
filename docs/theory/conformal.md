# Conformal foundations

## The idea in plain words

Suppose you have 19 pixels with known labels, and for each you measure how badly the model did on it. Now a new pixel
arrives. If it is just another pixel of the same kind, its "badness" is equally likely to land in any of the 20 possible
positions among the old ones. The chance that it is one of the two worst is therefore 2 in 20. Keep every class that would
*not* make the new pixel one of the worst cases, and the true class is kept 90% of the time.

That is all of conformal prediction. It needs no property of the network. The guarantee comes from counting.

## Symbols

* $Z_i=(X_i,Y_i)$, $i=1,\dots,n$: the calibration pixels, not used for training. $Z_{n+1}$: the test pixel.
* $s(x,y)$: the non-conformity score, any fixed function. $S_i=s(X_i,Y_i)$.
* $S_{(1)}\le\dots\le S_{(n)}$: the sorted calibration scores.
* $\alpha$: the allowed miss rate, 0.05 in the study.

## Assumptions

1. **The score is fixed before calibration.** The network is trained on other pixels, so calibration pixels and the test
   pixel are treated in exactly the same way.
2. **Exchangeability.** The joint distribution of $Z_1,\dots,Z_{n+1}$ does not change when their order is changed. Drawing
   independently from one distribution is enough, but independence is not required.

## The method

$$
k=\big\lceil (n+1)(1-\alpha)\big\rceil,\qquad
\hat q=\begin{cases} S_{(k)} & k\le n\\ +\infty & k>n\end{cases},\qquad
C(x)=\{\,y: s(x,y)\le\hat q\,\}.
$$

This is the function `conformal_qhat` used in every conformal notebook.

## Why it works, step by step

**Theorem** (Vovk et al., 2005 [1]; Papadopoulos et al., 2002 [2]). Under assumptions 1 and 2,
$P\big(Y_{n+1}\in C(X_{n+1})\big)\ge 1-\alpha$. If the scores have no ties, it is also at most
$1-\alpha+\frac1{n+1}$ (Lei et al., 2018 [3]).

**Step 1: turn coverage into a statement about scores.** By the definition of the set, $Y_{n+1}\in C(X_{n+1})$ exactly when
$S_{n+1}\le\hat q$. The set is built by testing all classes, but coverage depends only on the test at the true one.

**Step 2: the scores are exchangeable.** The same fixed function $s$ is applied to each $Z_i$, so reordering the pixels just
reorders the scores.

**Step 3: ranks are uniform.** Assume no ties, and let $R$ be the position of $S_{n+1}$ among all $n+1$ scores. By symmetry no
position is preferred, so $P(R=j)=\frac1{n+1}$ for each $j$.

**Step 4: remove the test score from the comparison.** We need: $S_{n+1}\le S_{(k)}$ (the $k$-th smallest of the $n$
*calibration* scores) exactly when $R\le k$. If $R\le k$, at most $k-1$ calibration scores lie below $S_{n+1}$, so the
$k$-th smallest one lies above it. If $R>k$, at least $k$ calibration scores lie below $S_{n+1}$, so $S_{(k)}$ does too.

**Step 5: count.**

$$
P(S_{n+1}\le\hat q)=P(R\le k)=\frac{k}{n+1}=\frac{\lceil(n+1)(1-\alpha)\rceil}{n+1}\ge 1-\alpha .
$$

Rounding up adds less than one, so $\frac{k}{n+1}<1-\alpha+\frac1{n+1}$. If $k>n$ the set contains every class and coverage
is 1. With ties, break them at random: the argument holds for the random order, and treating "equal" as "inside" can only
add coverage. $\blacksquare$

**Why $n+1$ and not $n$.** The new pixel takes part in the ranking. Using the plain 95th percentile of the $n$ scores ignores
it and gives slightly too little coverage. With large $n$ the difference is tiny; with a rare class of 20 pixels it matters.

**Why $+\infty$.** To claim 95% we must be able to point at a position with at most 5% of the ranks above it. With fewer than
$\lceil 1/\alpha\rceil-1=19$ calibration pixels no such position exists, and the only honest answer is "every class".

## Worked example

Take $\alpha=0.10$ and $n=19$ calibration pixels with sorted scores $1-p_y$:

| Position | 1–6 | 7–12 | 13–16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|
| Score | 0.02, 0.03, 0.05, 0.06, 0.08, 0.09 | 0.11, 0.13, 0.16, 0.19, 0.22, 0.27 | 0.31, 0.36, 0.44, 0.52 | 0.61 | **0.72** | 0.93 |

1. $k=\lceil 20\times0.9\rceil=18$, so $\hat q=S_{(18)}=0.72$.
2. A class is kept if $1-p_y\le 0.72$, that is, if $p_y\ge 0.28$.
3. A test pixel with $p=(0.55,\,0.30,\,0.10,\,0.05)$ gets $C=\{1,2\}$. A pixel with $p=(0.96,\,0.02,\,0.01,\,0.01)$ gets
   $C=\{1\}$.

**In the study.** Hisar-3 has $n=62{,}188$, so $k=\lceil 62{,}189\times0.95\rceil=59{,}080$, and the theorem places coverage
between 0.95 and 0.950016. The bound is extremely tight, *if* the assumptions hold.

## How far can one run be from 95%?

The theorem averages over calibration sets. In practice there is one, and its threshold is a bit lucky or unlucky.

**Derivation.** Let $F$ be the distribution function of the scores, assumed continuous, with independent pixels. Given the
calibration set, a new pixel is covered with probability $F(\hat q)=F(S_{(k)})$. Since $F(S_i)$ is uniform on $(0,1)$, this is
the $k$-th smallest of $n$ uniform numbers, and so (Vovk, 2012 [7])

$$
P\big(\text{covered}\mid\text{calibration set}\big)\sim\operatorname{Beta}(k,\;n+1-k),
\qquad \text{mean }\frac{k}{n+1},\qquad \text{sd}\approx\sqrt{\frac{\alpha(1-\alpha)}{n}} .
$$

For Hisar-3 this is $\operatorname{Beta}(59080,\,3109)$ with standard deviation 0.0009. The evaluation set, also 62,188
pixels, adds the same again when coverage is *measured*. Together: $\sqrt{0.0009^2+0.0009^2}\approx 0.0012$. If pixels were
independent, a measured coverage of 0.944 would be about five standard deviations low.

## The weak point: pixels are not independent

The study assigns whole $10\times10$ blocks to calibration or evaluation. That is needed for an honest test, because
neighbouring pixels are near copies of each other, but it has a price. Pixels in the same block resemble each
other far more than pixels in different blocks. Two things follow.

**The effective sample is smaller.** If $m$ pixels in a block have correlation $\rho$ in "covered or not", the variance of an
average is larger than under independence by the *design effect* $1+(m-1)\rho$ (Kish, 1965 [47]). *Illustration only, $\rho$ was
not measured here:* with $m=100$ and $\rho=0.3$ the factor is 30.7. Then 62,188 pixels carry the information of about 2,026
independent ones, and the 0.0012 above becomes about 0.007. A deviation of a few thousandths is then unremarkable.

**The guarantee itself can bend.** Barber et al. (2023) [48] show that without exchangeability

$$
P\big(Y_{n+1}\in C(X_{n+1})\big)\;\ge\;1-\alpha-\frac1{n+1}\sum_{i=1}^{n} d_{\mathrm{TV}}\big(Z,\,Z^{(i)}\big),
$$

where $Z$ is the whole sequence, $Z^{(i)}$ is the sequence with pixel $i$ and the test pixel swapped, and $d_{\mathrm{TV}}$ is
the total variation distance: how well one could tell the two apart. If swapping changes nothing, the sum is zero and the
theorem returns. If calibration blocks and evaluation blocks look different, the loss can be real.

This is the reason to expect shortfalls on small scenes with few blocks per class, and the dataset pages do report them. The
code assigns calibration and evaluation blocks by the same rule after a random shuffle, which makes the two groups similar. It
does not make individual pixels exchangeable, so on these data the 95% is a well-founded *target* that must be checked, not a
certainty.

## How to read a conformal set

* $C=\{4\}$: only class 4 is compatible with the model's usual behaviour on correct labels.
* $C=\{2,4\}$: the model cannot tell these apart at the 95% level.
* $C=\varnothing$: no class fits well. The pixel is unusual. It counts as a miss.
* All classes: the pixel carries no usable information, or the calibration set is too small.

The 95% belongs to the *procedure*, averaged over pixels. It is not the probability that this particular set is right: a set
with six classes is very likely right, and a confident single class at a field edge may be much less so.

## When it fails

* Calibration pixels were also used for training: their scores are too good and $\hat q$ is too small.
* Season, sensor or region changes between calibration and use.
* The reader wants coverage *per class* or *per place*. The theorem promises only the overall average. See
  [Class-wise coverage](classwise.md).

*Code:* `conformal_qhat` in `baseline/model_uncertainty_comparison.ipynb` and all later conformal notebooks.
*Sources:* [1], [2], [3], [4], [7], [47], [48].
