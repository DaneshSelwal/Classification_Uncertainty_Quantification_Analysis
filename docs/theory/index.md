# The mathematics of the study

These pages explain how each method in the study turns a trained classifier into a statement about uncertainty, and
why it works. Every page follows the same order: the idea in plain words, the symbols, the assumptions, the
derivation step by step, the proof of the guarantee (or a clear statement that there is none), a small example with
numbers, how to read the result, when it fails, and where the code differs from the original paper.

The formulas were checked against the notebooks of the main study
([`examples/hisar_3mts_uncertainty_quantification/`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/tree/main/examples/hisar_3mts_uncertainty_quantification)).
Numbers inside examples are made up to be easy to follow, unless the text says they come from a results table.

## The pages

| Page | Methods | Question it answers |
|---|---|---|
| [Softmax and calibration](calibration.md) | the three backbones | What does "0.83 for class 4" mean, and when is it wrong? |
| [Conformal foundations](conformal.md) | every conformal method | Why does counting ranks give a 95% guarantee? |
| [Conformal scores](scores.md) | LAC (split CP), APS, RAPS, SAPS | How should "this label looks wrong" be measured? |
| [Class-wise coverage](classwise.md) | class-conditional, clustered, RC3P | How are small and hard classes protected? |
| [Multi-head prediction](multi-head.md) | Multi-CP | How are seven sets combined into one valid set? |
| [Spatial methods](spatial.md) | SACP, Spatial Multi-CP | How do neighbouring pixels help? |
| [Deep ensembles](ensembles.md) | five-member ensembles | How is doubt split into data doubt and model doubt? |
| [Credal methods](credal.md) | CreDE, CREDIT | What if we keep a range of probabilities, not one? |
| [DAPM](dapm.md) | diffusion-based classification | What does the spread of generated labels tell us? |
| [Metrics](metrics.md) | all tables | How is each number computed and read? |

## Two different kinds of answer

The methods fall into two groups, and mixing them up is the easiest way to misread the results.

**Calibrated sets.** Conformal methods return a set of classes $C(x)$ and promise that the true class is inside with
probability at least $1-\alpha$. The promise is a theorem about *ranks*. It does not need the classifier to be good, or
even sensible. What it needs is that calibration and test pixels are exchangeable.

**Model-based measures.** Ensembles, credal methods and DAPM describe how unsure the *model* is. They can separate kinds of
uncertainty and point to unusual pixels, but nothing ties their numbers to an error rate. A model that is confidently
wrong gives a small uncertainty and a small set.

| Method | Output | Guarantee | Needs |
|---|---|---|---|
| Split CP, RAPS | set | marginal, $\ge 1-\alpha$ | exchangeable pixels |
| Class-conditional CP | set | within each class, $\ge 1-\alpha$ | exchangeable pixels within each class |
| Clustered CP | set | within each cluster of classes, $\ge 1-\alpha$ | the same within each cluster |
| RC3P | set | within each class, if the top-$k$ errors are known | the same, plus accurate rank errors |
| SACP | set | marginal, $\ge 1-\alpha$ | exchangeable pixels given the scene |
| Multi-CP, Spatial Multi-CP | set | marginal, $\ge 1-\alpha$ | exchangeable pixels |
| Deep ensemble | TU, AU, EU | none | members that disagree where data are scarce |
| CreDE, CREDIT | intervals and a set | none | the same |
| DAPM flip rate | certain / uncertain flag | none | a well-trained diffusion model |

## Notation

| Symbol | Meaning |
|---|---|
| $x$ | the input of one pixel: its $9\times 9\times B$ patch, with $B$ bands |
| $y \in \{1,\dots,C\}$ | its class; $C$ is the number of classes (8 for Hisar-3) |
| $p_k(x)$ | predicted probability of class $k$; $p(x)$ is the whole vector |
| $\pi_k(x)$ | the *true* conditional probability $P(Y=k\mid X=x)$, never known |
| $p_{(1)} \ge p_{(2)} \ge \dots$ | the probabilities sorted from largest to smallest |
| $r(x,y)$ | rank of class $y$: 1 for the most probable class |
| $\alpha$ | allowed miss rate, 0.05 in the whole study |
| $n$ | number of calibration pixels; $n_c$ is the number in class $c$ |
| $s(x,y)$ | non-conformity score: large when $y$ looks wrong for $x$ |
| $s_{(k)}$ | the $k$-th smallest calibration score |
| $\hat q$ | the conformal threshold |
| $C(x)$ | the prediction set; $\lvert C(x)\rvert$ is its size |
| $u$ | a random number, uniform on $(0,1)$ |
| $H(p)$ | Shannon entropy, $-\sum_k p_k\ln p_k$ |
| $\mathrm{KL}(a\,\Vert\,b)$ | Kullback–Leibler divergence, $\sum_k a_k\ln(a_k/b_k)\ge 0$ |
| $\mathbb 1[\cdot]$ | 1 if the statement is true, 0 otherwise |
| $(t)^+$ | $\max(t,0)$ |

## Where the code differs from the papers

Several notebooks adapt a published method. The results tables belong to the version in the code, not to the paper's.

| Method | The paper | The code in this study |
|---|---|---|
| Clustered CP | clusters classes by quantiles of their scores; very rare classes go to a "null" cluster | clusters classes by their mean feature vector; no null cluster |
| RC3P | one rank limit and threshold per class, quantile over all pixels of the class | quantile over the pixels that pass the rank limit; also searches looser limits for the smallest sets |
| SACP | averages over neighbours that are not training pixels | averages over all neighbours in the scene |
| Multi-CP | learns a region in the space of all head scores; trains heads to be diverse | intersection of the head sets at level $\alpha/K$; no diversity term in the loss |
| CreDE | trains networks that output intervals; measures uncertainty by the largest and smallest entropy in the credal set | minimum and maximum of ordinary ensemble members; entropy of the mean and mean entropy |
| CREDIT | student learns the intersection probability, widths and one weight | student learns the mean, lower bounds, widths and aleatoric uncertainty |
| DAPM | diffusion ends in noise centred on the classifier's guess; t-test for selection | diffusion ends in noise centred on zero; flip rate instead of the t-test |

Each page gives the details and what the difference means for the reader. Full citations are in the
[References](../references.md); numbers in square brackets point there.
