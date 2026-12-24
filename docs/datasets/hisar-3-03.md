# 03 · Deep ensembles

*Hisar-3, main study*


Notebook: [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Deep ensembles](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/ensembles/).*

## What this notebook does

It trains a **deep ensemble**: $M = 5$ copies of each backbone, identical except for their random seed (43–47). The seed changes the initial weights and the training order. Different members end in different minima of the loss, so they agree on easy pixels and disagree where the data does not pin down the answer. That disagreement is the raw material for the credal methods in notebooks `04` and `05`.

## Training settings

Each member is trained for up to 25 epochs with:

* for GFNet and ViT, AdamW (learning rate $3\times10^{-4}$, weight decay $10^{-4}$, gradient clipping at norm 1.0) and a cosine-decay schedule;
* for GFNet and ViT, cross-entropy with label smoothing 0.05, where the target for the true class is $0.95 + 0.05/8$ instead of 1. This keeps members from becoming over-confident.

The weights of the last epoch are saved; no best checkpoint is selected for ensemble members. AlexNet is trained with Adagrad, its own legacy learning-rate schedule and plain labels (no smoothing).

## The ensemble prediction and its uncertainty

With member outputs $p^{(1)},\dots,p^{(M)}$, the ensemble predicts the average

$$
\bar p(x) = \frac1M \sum_{m=1}^M p^{(m)}(x),
$$

and its total uncertainty splits exactly into two parts:

$$
\underbrace{H\big(\bar p\big)}_{\text{total}} \;=\; \underbrace{\frac1M\sum_m H\big(p^{(m)}\big)}_{\text{aleatoric}} \;+\; \underbrace{\Big[H\big(\bar p\big) - \frac1M\sum_m H\big(p^{(m)}\big)\Big]}_{\text{epistemic (mutual information)}},
\qquad H(p) = -\sum_k p_k \log p_k .
$$

* **Aleatoric** (data) uncertainty is the mean entropy of the individual members. It is high when every member is itself unsure, for example a mixed pixel half wheat and half soil. More training cannot reduce it.
* **Epistemic** (model) uncertainty is the extra entropy created by disagreement. It is high when each member is confident but they choose different classes. More data or a better model can reduce it.

All values are divided by $\log 8$, so each lies in $[0, 1]$.

## Worked example

Five members predict a pixel (only the two leading classes shown; the remaining 0.10 is spread over the other six classes):

| Member | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|
| Class 1 | 0.70 | 0.50 | 0.60 | 0.30 | 0.65 | 0.55 |
| Class 2 | 0.20 | 0.40 | 0.30 | 0.60 | 0.25 | 0.35 |

This gives total uncertainty $\text{TU} = H(\bar p)/\log 8 = 0.532$ and aleatoric uncertainty $\text{AU} = 0.509$, so epistemic uncertainty is $\text{EU} = 0.023$. Most of the doubt is aleatoric: every member already hesitates between the two classes. If instead member 4 had said Class 2 with 0.99 and the others Class 1 with 0.99, AU would be near 0 and nearly all uncertainty would be epistemic.

The table below lists the 15 trained members, so the spread between seeds can be seen directly.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 5.** The five ensemble members of each backbone on held-out pixels, sorted by accuracy. The members differ only in their random seed.</p>

| Backbone | Member | Accuracy | Macro F1 | Cohen's κ | NLL | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 1 | 0.778 | 0.493 | 0.705 | 0.919 | 0.111 |
|  | 2 | 0.770 | 0.497 | 0.698 | 1.087 | 0.126 |
|  | 3 | 0.767 | 0.497 | 0.695 | 1.090 | 0.116 |
|  | 4 | 0.760 | 0.490 | 0.688 | 1.064 | 0.106 |
|  | 5 | 0.743 | 0.475 | 0.667 | 1.332 | 0.151 |
| GFNet | 1 | 0.908 | 0.870 | 0.882 | 0.478 | 0.070 |
|  | 2 | 0.908 | 0.874 | 0.881 | 0.483 | 0.071 |
|  | 3 | 0.908 | 0.871 | 0.881 | 0.478 | 0.070 |
|  | 4 | 0.906 | 0.868 | 0.879 | 0.496 | 0.072 |
|  | 5 | 0.904 | 0.868 | 0.876 | 0.498 | 0.074 |
| ViT | 1 | 0.900 | 0.854 | 0.871 | 0.407 | 0.036 |
|  | 2 | 0.898 | 0.849 | 0.868 | 0.435 | 0.042 |
|  | 3 | 0.896 | 0.857 | 0.866 | 0.424 | 0.040 |
|  | 4 | 0.896 | 0.850 | 0.866 | 0.437 | 0.044 |
|  | 5 | 0.895 | 0.846 | 0.864 | 0.446 | 0.044 |

Changing only the seed moves accuracy by AlexNet 0.743–0.778, GFNet 0.904–0.908, ViT 0.895–0.900. This spread is the disagreement that notebooks 04 and 05 turn into epistemic uncertainty.

