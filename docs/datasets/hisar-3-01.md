# 01 · Conformal prediction

*Hisar-3, main study*


Notebook: [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Conformal foundations](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/conformal/) · [Scores](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/scores/) · [Class-wise coverage](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/classwise/).*

## What this notebook does

A classifier's softmax output says "0.83 for class 4", but nothing guarantees that 0.83 is right. Conformal prediction turns any trained model into a set predictor $C(x) \subseteq \lbrace1,\dots,8\rbrace$ with a guarantee: for a new pixel,

$$
\Pr\big(y \in C(x)\big) \;\ge\; 1 - \alpha, \qquad \alpha = 0.05 .
$$

This holds whatever the model, as long as calibration and test pixels are *exchangeable*, meaning their order carries no information. Here whole blocks of pixels go to one side or the other, so exchangeability is only approximate and the coverage has to be checked, as the tables below do. The notebook loads the three baseline models from `00` and compares five conformal methods. All five use the same 62,188 calibration pixels and are scored on the same 62,188 evaluation pixels.

## The general recipe

1. Choose a **non-conformity score** $s(x, y)$: large when label $y$ looks unlikely for pixel $x$.
2. Compute it on each calibration pixel with its true label: $s_i = s(x_i, y_i)$, for $i = 1,\dots,n$.
3. Take the conservative empirical quantile:

    $$
    \hat q = s_{(k)}, \qquad k = \big\lceil (n+1)(1-\alpha) \big\rceil ,
    $$

    where $s_{(k)}$ is the $k$-th smallest score. If $k > n$, then $\hat q = +\infty$ and every class is kept.

4. For a new pixel, keep every class that scores below the threshold: $C(x) = \lbrace\, y : s(x,y) \le \hat q \,\rbrace$.

With $n = 62{,}188$: $k = \lceil 62{,}189 \times 0.95 \rceil = 59{,}080$. So $\hat q$ is the 59,080-th smallest of the 62,188 calibration scores.

**Why it works.** The test score is exchangeable with the $n$ calibration scores. Its rank among all $n+1$ scores is therefore uniformly distributed, so it falls at or below position $k$ with probability $k/(n+1) \ge 1-\alpha$.

## Method 1: split conformal prediction (split CP)

$$
s(x,y) = 1 - p_y(x), \qquad C(x) = \lbrace\, y : p_y(x) \ge 1 - \hat q \,\rbrace.
$$

*Worked example.* Suppose the 59,080-th smallest calibration score is $\hat q = 0.70$, so a class is kept if $p_y \ge 0.30$.

* Pixel A has $p = (0.62, 0.31, 0.04, \dots)$. Classes 1 and 2 pass, so $C = \lbrace1, 2\rbrace$: the model cannot reliably separate them.
* Pixel B has $p = (0.97, 0.02, \dots)$. Only class 1 passes, so $C = \lbrace1\rbrace$, a confident single-class set.

A single $\hat q$ is shared by all classes. The guarantee is therefore *on average over pixels*: a small, hard class can fall below 95% while large easy classes push the average above it.

## Method 2: class-conditional CP

A separate threshold is computed for each class $c$, using only the calibration pixels whose true label is $c$:

$$
\hat q_c = \text{quantile of } \lbrace\, 1 - p_c(x_i) : y_i = c \,\rbrace, \qquad C(x) = \lbrace\, c : p_c(x) \ge 1 - \hat q_c \,\rbrace.
$$

Coverage now holds *within every class*: $\Pr(y \in C(x) \mid y = c) \ge 0.95$. The cost is larger sets, because a hard class receives a lenient threshold.

*Example.* Suppose Class 3 has only a few hundred calibration pixels and the model often gives them $p_3 \approx 0.10$. Its threshold becomes $1 - \hat q_3 \approx 0.05$, so class 3 is added to many sets. This is why the class-conditional set sizes in the table below are larger than split CP's.

## Method 3: RAPS (regularised adaptive prediction sets)

Sort the classes by probability, $p_{(1)} \ge p_{(2)} \ge \dots$, and let $r(y)$ be the rank of label $y$. The score is

$$
s(x,y,u) = \sum_{j < r(y)} p_{(j)} \;+\; u\,p_y \;+\; \lambda\,\big(r(y) - k_{\text{reg}}\big)^+, \qquad u \sim U(0,1),
$$

with $\lambda = 0.01$ and $k_{\text{reg}} = 1$. The first term is the probability mass ranked above $y$. The random $u\,p_y$ term breaks ties, so coverage is as close to $1-\alpha$ as the sample size allows. The penalty makes deep ranks costly, which discourages long sets of improbable classes.

*Worked example.* Take $p_{(1..3)} = (0.60, 0.30, 0.06)$, $u = 0.5$ and $\hat q = 0.85$:

* rank 1: $0 + 0.5 \times 0.60 + 0 = 0.30 \le 0.85$, kept;
* rank 2: $0.60 + 0.5 \times 0.30 + 0.01 \times 1 = 0.76 \le 0.85$, kept;
* rank 3: $0.90 + 0.5 \times 0.06 + 0.01 \times 2 = 0.95 > 0.85$, dropped.

So $C = \lbrace(1), (2)\rbrace$.

## Method 4: clustered CP

Class-conditional CP is data-hungry: rare classes get noisy thresholds. Clustered CP pools classes that *behave alike* and computes one threshold per pool:

1. Split the calibration set into two random halves.
2. On the first half, embed each pixel with the model's penultimate layer and average the embeddings per class. This gives one prototype vector per class.
3. Group the 8 prototypes into $k = 4$ clusters with k-means.
4. On the second half, compute one split-CP threshold per cluster from the pixels whose true class belongs to it. Each class uses its cluster's threshold.

Using separate halves for clustering and calibration keeps the guarantee valid *within each cluster*. Coverage of a single class holds only as far as the classes in its cluster behave alike. (The original method clusters classes by their score quantiles; the notebook uses mean features.)

## Method 5: RC3P (rank-calibrated class-conditional CP)

RC3P keeps class-conditional coverage but shrinks the sets by also limiting **ranks**. From the calibration data it measures, for each class $c$, the top-$k$ error $\varepsilon_c(k)$: how often the true class $c$ is not among the model's top $k$. It then searches for per-class rank limits $k_c$ and thresholds such that

$$
C(x) = \lbrace\, c : p_c(x) \ge 1 - \hat q_c \ \text{ and } \ \operatorname{rank}_x(c) \le k_c \,\rbrace
$$

still has per-class coverage of at least $1-\alpha$. Among the candidates it keeps the one with the smallest average set size. The class-level significance level is tightened to $\alpha - 0.1/\sqrt{n/C}$, here $0.05 - 0.1/\sqrt{62188/8} = 0.0489$, to absorb the error made when estimating $\varepsilon_c(k)$.

## How the results are read

* **Coverage**: the fraction of evaluation pixels whose set contains the true class. The target is 0.95; small deviations are sampling noise.
* **Average set size**: how many classes a set contains on average. Coverage only matters if the sets are small; a set of all 8 classes always covers.
* **Singleton rate**: the share of sets with exactly one class, i.e. confident predictions.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.947 / 2.04 | 0.946 / 1.20 | 0.949 / 1.16 |
| RAPS | 0.950 / 2.15 | 0.947 / 1.23 | 0.950 / 1.20 |
| Class-conditional CP | 0.946 / 2.62 | 0.946 / 1.83 | 0.948 / 2.53 |
| Clustered CP | 0.953 / 2.41 | 0.944 / 1.24 | 0.948 / 2.16 |
| RC3P | 0.947 / 2.61 | 0.947 / 1.60 | 0.951 / 2.38 |

<figure markdown="span">
  ![Figure 4](../../assets/hisar-3/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 1.2 classes per pixel on average, the other backbones 2.0 (AlexNet), 1.2 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/hisar-3/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene.

<figure markdown="span">
  ![Figure 6](../../assets/hisar-3/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.</figcaption>
</figure>

