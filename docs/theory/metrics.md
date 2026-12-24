# Metrics: how every number is computed and read

## Which pixels are counted

| Table | Pixels used |
|---|---|
| Accuracy, F1, κ, NLL, Brier, ECE; credal coverage and size; DAPM accuracy | all held-out labelled pixels: calibration + evaluation (124,376 for Hisar-3) |
| Conformal coverage and set size | evaluation pixels only (62,188), because calibration pixels set the threshold |
| CREDIT's mean AU, EU, TU | held-out labelled pixels |
| CreDE's mean AU, EU, TU; mean flip rate and gap; share of uncertain pixels | every pixel of the scene, labelled or not |

Two numbers can be compared only if they are taken over the same pixels.

**Symbols.** $N$ is the number of pixels counted, $p_k(x_i)$ the predicted probability, $\hat y_i$ the predicted and $y_i$ the true class, $C(x_i)$ the prediction set.

## Quality of the classification

**Accuracy** is $\frac1N\sum_i\mathbb 1[\hat y_i=y_i]$.

**Cohen's κ** [32] asks how much of the agreement goes beyond luck. Let $p_o$ be the accuracy. If map and reference were independent with the same class shares, they would agree on
$p_e=\sum_k(\text{share of }k\text{ in reference})(\text{share of }k\text{ in map})$. Then

$$
\kappa=\frac{p_o-p_e}{1-p_e}.
$$

It is 1 for perfect agreement and 0 for luck. *Example:* two classes, accuracy 0.80, reference shares 0.60/0.40, map shares 0.65/0.35. Then $p_e=0.39+0.14=0.53$ and $\kappa=0.27/0.47=0.574$.

**Macro F1.** For class $k$ with precision $P_k$ and recall $R_k$, $F_k=2P_kR_k/(P_k+R_k)$. The harmonic mean is close to the smaller of the two, so neither can hide a bad partner. Macro F1 averages $F_k$ over classes with equal weight, so a rare class counts as much
as a common one. A macro F1 far below accuracy means that small classes are being missed.

## Quality of the probabilities

### Negative log-likelihood (NLL)

$\text{NLL}=-\frac1N\sum_i\ln p_{y_i}(x_i)$. In expectation it equals $E\,H(\pi)+E\,\mathrm{KL}(\pi\Vert p)$ and is smallest at the true probabilities ([proof](calibration.md)). It has no upper limit: one pixel with $p_y=10^{-6}$ costs 13.8. A
large NLL together with a moderate Brier score points to a few very confident mistakes.

### Brier score

$$
\text{Brier}=\frac1N\sum_i\sum_k\big(p_k(x_i)-\mathbb 1[y_i=k]\big)^2\in[0,2].
$$

The study's version sums over classes, so its range is 0 to 2, not 0 to 1 [33].

**What it measures.** Let $e_Y$ be the one-hot label and $m(p)=E[e_Y\mid p]$ the true class shares among pixels that receive the prediction $p$. Write $p-e_Y=(p-m)+(m-e_Y)$. Given $p$, the first bracket is fixed and the second has mean zero, so the
cross term vanishes:

$$
E\Vert p-e_Y\Vert^2=\underbrace{E\Vert p-m(p)\Vert^2}_{\text{calibration error}}+\underbrace{E\Vert m(p)-e_Y\Vert^2}_{\text{remaining doubt}} .
$$

The first part can be repaired by relabelling the probabilities. The second cannot; it is small only if the predictions separate the classes well. The idea goes back to Murphy (1973) [55]. Taking $p$ equal to the true $\pi(x)$ makes the first part zero and the second as small as possible,
so this score is proper too.

### Example for both

| $p$ | True class | $-\ln p_y$ | Brier |
|---|---|---|---|
| (0.90, 0.06, 0.04) | 1 | 0.105 | 0.015 |
| (0.80, 0.15, 0.05) | 1 | 0.223 | 0.065 |
| (0.60, 0.30, 0.10) | 2 | 1.204 | 0.860 |
| (0.55, 0.35, 0.10) | 1 | 0.598 | 0.335 |
| (0.95, 0.03, 0.02) | 1 | 0.051 | 0.004 |
| **mean** | | **0.436** | **0.256** |

One wrong pixel out of five supplies more than half of either score.

### Expected calibration error (ECE)

Sort pixels into 15 equal-width bins $B_1,\dots,B_{15}$ by their confidence. In each, compare the share of correct pixels with the mean confidence:

$$
\text{ECE}=\sum_{m=1}^{15}\frac{\lvert B_m\rvert}{N}\,\big\lvert\operatorname{acc}(B_m)-\operatorname{conf}(B_m)\big\rvert .
$$

*Example.* 1,000 pixels: 400 with mean confidence 0.83 and accuracy 0.76; 600 with mean confidence 0.97 and accuracy 0.95. ECE $=0.4\times0.07+0.6\times0.02=0.040$.

**Two biases to know.**

1. *Bins hide errors.* Inside a bin, over- and under-confidence cancel. In formulas, $\lvert E[\text{acc}-\text{conf}\mid B]\rvert\le E\big[\lvert\text{acc}-\text{conf}\rvert\mid B\big]$, so with unlimited data the binned value is at most the true average gap.
2. *Noise adds errors.* With few pixels per bin, accuracy differs from confidence by chance, and the absolute value turns each difference into a positive amount. A perfectly calibrated model has ECE above zero.

With 124,376 pixels the second is small. ECE is also not a proper score: a model that always outputs the class shares of the scene is perfectly calibrated and useless. Never read ECE without accuracy [34], [35].

## Quality of the sets

$$
\text{coverage}=\frac1N\sum_i\mathbb 1[y_i\in C(x_i)],\qquad\text{average set size}=\frac1N\sum_i\lvert C(x_i)\rvert .
$$

* **Class coverage** is coverage among the pixels of one class. "Mean class coverage" averages these with equal weight.
* **Singleton rate** is the share of sets with one class; **empty rate** the share with none. An empty set always counts as a miss.

**Read coverage first.** A set of all 8 classes has coverage 1, and an empty set has size 0. Size alone means nothing. If two methods differ in coverage, the smaller set may simply be the less careful one.

**How exact is a coverage value?** For fixed models and independent pixels, the standard error is $\sqrt{0.95\times0.05/N}$: 0.0009 for $N=62{,}188$ and 0.007 for a class with 901 pixels. A lucky or unlucky threshold adds about the same again.
Real pixels resemble their neighbours, so the true uncertainty is larger ([why](conformal.md#the-weak-point-pixels-are-not-independent)). Retraining adds more; see [run-to-run variation](../reproducibility.md#run-to-run-variation).

**Can coverage and accuracy be linked?** If a set always contains the predicted class, coverage is at least the accuracy. That holds for CreDE and for every LAC set that is not empty (with one common threshold). Coverage *above* accuracy is what the extra classes buy: ViT has accuracy 0.904 and reaches
0.949 with 1.16 classes on average.

## Uncertainty maps

The word "uncertain" has a different rule in each method. The shares cannot be compared across rows.

| Method | A pixel is uncertain when |
|---|---|
| Split, class-conditional, RC3P, SACP | its set does not hold exactly one class (empty sets included) |
| Multi-CP, Spatial Multi-CP | its set size is at or above the scene's 90th percentile |
| CreDE | AU > 0.5, EU > 0.2 or TU > 0.7, one map for each |
| DAPM | more than 5% of its 30 draws change the class |

*Code:* `compute_set_metrics`, `per_class_coverage_df`, `expected_calibration_error`, `multiclass_brier_score`. *Sources:* [32], [33], [34], [35], [55].
