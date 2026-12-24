# Credal methods: CreDE and CREDIT

## The idea in plain words

Averaging five members into one vector throws away how much they differed. A credal method keeps the range: "class 1 has a probability somewhere between 0.30 and 0.70".
If the lowest value of one class is above the highest value of another, the second can be ruled out whatever the right member is. If the ranges overlap, both stay.

**CreDE** reads the ranges directly from the five members. **CREDIT** trains one network to predict them, so that a single pass is enough.

## Symbols

* $\ell_k=\min_m p^{(m)}_k$ and $u_k=\max_m p^{(m)}_k$: lower and upper probability of class $k$; $\Delta_k=u_k-\ell_k$: the width.
* $\mathcal Q$: the credal set, all probability vectors that respect the ranges:

$$
\mathcal Q=\Big\{q:\;\ell_k\le q_k\le u_k\text{ for all }k,\;\;\sum_k q_k=1\Big\}.
$$

* $C(x)$: the set of classes that cannot be ruled out.

**Assumption.** The truth is described well enough by *some* mixture of the members. Nothing in the method can check this.

## Is the credal set a proper object?

**Claim.** $\mathcal Q$ is never empty and contains every member and every average of members.

**Proof.** Each member satisfies $\ell_k\le p^{(m)}_k\le u_k$ by definition of minimum and maximum, and sums to one. So every member is in $\mathcal Q$. The conditions
are linear, so $\mathcal Q$ is convex and contains all weighted averages, $\bar p$ included. $\blacksquare$

It follows that $\sum_k\ell_k\le1\le\sum_k u_k$, the condition for probability intervals given by De Campos, Huete and Moral (1994) [50]. $\mathcal Q$ is usually *larger* than the
set of averages, because it lets each class move within its range separately.

## From ranges to a set of classes: interval dominance

$$
k\in C(x)\iff u_k(x)\ge\max_j\ell_j(x).
$$

**Why.** Suppose $u_k<\ell_j$ for some $j$. Then every $q\in\mathcal Q$ has $q_k\le u_k<\ell_j\le q_j$: whichever description is right, $j$ is more probable than $k$. Removing $k$ is safe
under the assumption. This rule is called interval dominance (Troffaes, 2007 [17]). It is cautious: it can keep a class that is never the most probable one in
$\mathcal Q$, because it compares two classes at their extremes at the same time.

**What can be proved about these sets**

1. *Never empty.* The class with the largest lower bound satisfies $u_k\ge\ell_k=\max_j\ell_j$.
2. *Contains every member's favourite, and the ensemble's.* If $k$ is the top class of some $q\in\mathcal Q$, then $u_k\ge q_k\ge q_j\ge\ell_j$ for all $j$.
3. *Grows with more members.* A new member can only raise $u_k$ and lower $\max_j\ell_j$. So a class once in the set never leaves.
4. *One member gives one class* (apart from ties): then $u=\ell=p$.

**What cannot be proved: coverage.** By point 2 the true class is in the set whenever *some* member predicts it, so coverage is at least that share of pixels. But if all
members make the same mistake with confidence, the set is that single wrong class. No choice of $M$ yields 95%. By point 3 more members raise coverage, but to
no known value. If a guarantee is needed, [conformal prediction](conformal.md) must be applied on top.

## Measuring the uncertainty

The code uses the ensemble split for CreDE ([derivation](ensembles.md)):

$$
\text{TU}=\frac{H(\bar p)}{\ln C},\qquad\text{AU}=\frac{1}{M\ln C}\sum_m H\big(p^{(m)}\big),\qquad\text{EU}=\text{TU}-\text{AU}.
$$

The credal literature, and both papers, use the extreme entropies in the set instead: $\text{TU}^{\mathcal Q}=\max_{q\in\mathcal Q}H(q)$, $\text{AU}^{\mathcal Q}=\min_{q\in\mathcal Q}H(q)$ and
$\text{EU}^{\mathcal Q}$ is the difference, each divided by $\ln C$.

**The code's EU is never larger.** Because $\bar p\in\mathcal Q$, $\max H\ge H(\bar p)$. Because each member is in $\mathcal Q$, $\min H\le\min_m H(p^{(m)})\le\text{AU}\ln C$. Subtract:
$\text{EU}^{\mathcal Q}\ge\text{EU}$. $\blacksquare$ So the EU values in this study cannot be compared with values in the credal papers.

## Worked example

Three members, three classes:

| | Class 1 | Class 2 | Class 3 |
|---|---|---|---|
| Member 1 | 0.70 | 0.20 | 0.10 |
| Member 2 | 0.50 | 0.40 | 0.10 |
| Member 3 | 0.60 | 0.20 | 0.20 |
| $[\ell_k,u_k]$ | [0.50, 0.70] | [0.20, 0.40] | [0.10, 0.20] |

* Largest lower bound: 0.50. Class 2 has $u_2=0.40<0.50$ and class 3 has $0.20<0.50$. The set is $\{1\}$: the members differ, but not about the winner.
* Code: TU 0.844, AU 0.818, EU 0.027.
* Extreme entropies: the maximum is at $(0.5,0.3,0.2)$, giving 0.937; the minimum is at $(0.7,0.2,0.1)$, giving 0.730; the difference is 0.207, about eight times the code's EU.

With the five members of the [ensemble example](ensembles.md), class 1 has [0.30, 0.70] and class 2 has [0.20, 0.60]. Now $0.60\ge0.30$, and the set is $\{1,2\}$.

## CreDE: what the code computes, and the paper

The code takes the minimum and maximum over five ordinary networks. In the original CreDE (Wang et al., 2024 [18]) each member is itself trained to output an *interval*: a
loss for the upper bound follows the training data, a loss for the lower bound concentrates on the hardest samples of each batch, and the members' intervals are averaged. The
code's construction is the one the same authors call the *credal wrapper* of an ensemble (Wang et al., 2025 [49]). It keeps the name CreDE in this study.

## CREDIT: one network instead of five

### Targets

For each **training** pixel the five teachers give four targets: the mean $\bar p$, the lower bounds $\ell$, the widths $\Delta$, and the aleatoric part $a=\text{AU}$. The student has a softmax head for
$\bar p$ and sigmoid heads for $\ell$, $\Delta$ and $a$.

### The loss, and what its minimum is

$$
\mathcal L=\mathrm{KL}(\bar p\,\Vert\,\hat p)+\frac12\cdot\frac1C\sum_k(\ell_k-\hat\ell_k)^2+\frac12\cdot\frac1C\sum_k(\Delta_k-\hat\Delta_k)^2+\frac12\,(a-\hat a)^2 .
$$

The factor $1/C$ comes from Keras, whose mean squared error averages over the classes.

*First term.* $\mathrm{KL}(\bar p\Vert\hat p)=-\sum_k\bar p_k\ln\hat p_k-H(\bar p)$ and the last part does not depend on the student. This is cross-entropy with soft labels, and it is smallest at
$\hat p=\bar p$ ([proof](calibration.md)). *Squared terms.* $E(T-\hat t)^2$ is smallest when $\hat t$ is the mean of $T$. So a perfect student returns the teachers' values averaged over
pixels that look the same to it. $\blacksquare$

### From the heads to uncertainty

$$
\hat{\text{TU}}=\frac{H(\hat p)}{\ln C},\quad\hat{\text{AU}}=\min(\hat a,\hat{\text{TU}}),\quad\hat{\text{EU}}=\hat{\text{TU}}-\hat{\text{AU}},\qquad
[\hat\ell_k,\;\min(1,\hat\ell_k+\hat\Delta_k)] .
$$

The minimum keeps EU non-negative. The set is formed by interval dominance, as above.

*Example of the loss, $C=3$.* The teachers give $\bar p=(0.6,0.3,0.1)$; the student says $(0.7,0.2,0.1)$. The KL term is 0.029. If two widths are each wrong by 0.2, the width term is
$\frac12\cdot\frac{0.04+0.04}{3}=0.013$. A serious error in the ranges costs less than a mild error in the mean.

### What is lost without the ensemble

The claims proved for CreDE need all bounds to come from the same members. The student's heads are separate outputs, so its ranges need not contain $\hat p$, need not satisfy
$\sum\hat\ell_k\le1\le\sum\hat u_k$, and the set need not contain the student's own prediction. Table 6 of the [main study](../datasets/hisar-3-04.md) shows a trace of this: the GFNet and ViT sets
hold one class on average, and their coverage (0.785 and 0.756) is slightly *below* the accuracy (0.786 and 0.759).

### Where the code differs from the paper

Wang et al. (2026) [19] train the student on the *intersection probability*

$$
p^*_k=\ell_k+\beta\,\Delta_k,\qquad\beta=\frac{1-\sum_j\ell_j}{\sum_j\Delta_j},
$$

which moves every class the same fraction $\beta$ up its range so that the sum is one (Cuzzolin, 2022 [51]). The student predicts $p^*$, $\Delta$ and $\beta$, and the bounds are *rebuilt* as
$p^*_k-\beta\Delta_k$ and $p^*_k+(1-\beta)\Delta_k$. Since $\beta\in[0,1]$, these satisfy $\sum\ell\le1\le\sum u$ and contain $p^*$ by construction. The code predicts the mean and the lower bounds with
separate heads, which gives up that property. In the example above $\beta=(1-0.8)/0.5=0.4$ and $p^*=(0.58,0.28,0.14)$, against the mean $(0.600,0.267,0.133)$.

The paper sums the squared errors over classes with weight 1. The code averages them with weight ½, so with 8 classes each width error counts one sixteenth as much.

### Why the student's ranges come out narrow

The results show very narrow ranges for GFNet and ViT. The formulas suggest two reasons; they were not tested separately. The targets come from *training* pixels, where the five teachers have
seen the answer and agree more than they do elsewhere, so the student learns that disagreement is rare. And the width errors weigh little in the loss.

## How to read the results

* Judge a credal set by coverage **and** size, next to a conformal set. In Table 7 of the [main study](../datasets/hisar-3-05.md), CreDE reaches 0.956 with 1.28 classes for ViT, but only 0.830 for
  AlexNet. No setting was chosen to aim at 0.95; the first value is a finding, not a promise.
* CreDE's mean AU, EU and TU are averages over **every pixel of the scene**, while CREDIT's are averages over the held-out labelled pixels. Do not read their difference as an effect of the method alone.
* The coverage of both is measured on calibration plus evaluation pixels, since neither uses the calibration pixels.

## When it fails

* All members share a mistake: narrow ranges, one wrong class, no warning.
* One outlying member widens every range and enlarges the set: minimum and maximum are the least robust summaries.
* A student is a copy of a copy. It cannot know more than its teachers and, far from the training data, it need not imitate them at all.

*Code:* `credal_set_metrics`, `evaluate_homogeneous_ensemble`, `generate_credit_targets`, `credit_uncertainty`. *Sources:* [17], [18], [19], [49], [50], [51].
