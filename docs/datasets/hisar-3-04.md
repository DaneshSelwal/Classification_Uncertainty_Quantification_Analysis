# 04 · CREDIT: credal distillation

*Hisar-3, main study*


Notebook: [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Credal methods](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/credal/).*

## What this notebook does

A deep ensemble needs five forward passes per pixel. **CREDIT** (the student of *credal ensemble distillation*) trains a single *student* network to reproduce, in one pass, what the five-member ensemble from `03` knows. That includes how much the members disagree.

## Step 1: teacher targets from the ensemble

For every training pixel the five teachers' outputs $p^{(1..5)}$ are summarised into four targets:

$$
p^\star = \frac15\sum_m p^{(m)}, \qquad
p^{\text{low}}_k = \min_m p^{(m)}_k, \qquad
\Delta_k = \max_m p^{(m)}_k - \min_m p^{(m)}_k, \qquad
a = \frac{1}{5\log 8}\sum_m H\big(p^{(m)}\big).
$$

$[p^{\text{low}}_k,\; p^{\text{low}}_k + \Delta_k]$ is the interval of probabilities the ensemble gives class $k$, a *credal interval*. $a$ is the ensemble's aleatoric uncertainty (see notebook `03`).

## Step 2: the student

The backbone's penultimate layer feeds four output heads:

| Head | Activation | Learns | Loss |
|---|---|---|---|
| $\hat p^\star$ | softmax (8) | ensemble mean | KL divergence, weight 1.0 |
| $\hat p^{\text{low}}$ | sigmoid (8) | lower bounds | squared error, weight 0.5 |
| $\hat \Delta$ | sigmoid (8) | interval widths | squared error, weight 0.5 |
| $\hat a$ | sigmoid (1) | aleatoric uncertainty | squared error, weight 0.5 |

$$
\mathcal L = \mathrm{KL}\big(p^\star \,\Vert\, \hat p^\star\big) + \frac{0.5}{8}\,\Vert p^{\text{low}} - \hat p^{\text{low}}\Vert^2 + \frac{0.5}{8}\,\Vert\Delta - \hat\Delta\Vert^2 + 0.5\,(a - \hat a)^2 .
$$

## Step 3: uncertainty and credal sets from one forward pass

$$
\text{TU} = \frac{H(\hat p^\star)}{\log 8}, \qquad \text{AU} = \min(\hat a,\ \text{TU}), \qquad \text{EU} = \text{TU} - \text{AU}.
$$

The predicted intervals $[\ell_k, u_k] = [\hat p^{\text{low}}_k,\ \min(1, \hat p^{\text{low}}_k + \hat\Delta_k)]$ define a **credal set** by *interval dominance*. Class $k$ is excluded only if some other class is certainly more probable:

$$
C(x) = \lbrace\, k : u_k(x) \ge \max_j \ell_j(x) \,\rbrace.
$$

## Worked example

Use the five members from the example in `03`. The class-1 interval is $[0.30, 0.70]$, the class-2 interval is $[0.20, 0.60]$, and every other class has an upper bound of at most 0.04.

* The largest lower bound is $\max_j \ell_j = 0.30$ (class 1).
* Class 2: $u_2 = 0.60 \ge 0.30$, so it stays.
* Every other class: $u_k \le 0.04 < 0.30$, so it is dropped.

The credal set is $\lbrace1, 2\rbrace$. If the members had agreed, for example class 1 in $[0.80, 0.85]$ and class 2 in $[0.10, 0.15]$, class 2's upper bound 0.15 would fall below 0.80, giving the single-class set $\lbrace1\rbrace$.

## What a credal set does and does not promise

A credal set reflects the ensemble's disagreement. It is **not** calibrated against held-out data, so unlike the conformal sets of `01` it has **no coverage guarantee**. Its coverage is measured on the evaluation pixels and reported for comparison.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 6.** CREDIT students on held-out pixels. AU, EU and TU are mean normalised uncertainties; the credal sets have **no coverage guarantee**.</p>

| Backbone | Accuracy | Cohen's κ | ECE | AU | EU | TU | Credal coverage | Avg set size |
|---|---|---|---|---|---|---|---|---|
| AlexNet | 0.768 | 0.696 | 0.115 | 0.185 | 0.030 | 0.215 | 0.830 | 1.55 |
| GFNet | 0.786 | 0.718 | 0.147 | 0.017 | 0.089 | 0.106 | 0.785 | 1.00 |
| ViT | 0.759 | 0.674 | 0.104 | 0.126 | 0.141 | 0.267 | 0.756 | 1.00 |

For GFNet and ViT the students' credal sets are almost always a single class (average size 1.00), so their coverage is close to their accuracy. The students are also clearly less accurate than the ensemble members they imitate (Table above: about 0.91 for GFNet and 0.90 for ViT), and they predict very narrow intervals: in this run, distillation lost most of the members' disagreement. Compare with CreDE below, which uses the members themselves.

