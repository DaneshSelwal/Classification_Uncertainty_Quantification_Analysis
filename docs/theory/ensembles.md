# Deep ensembles and the two kinds of doubt

## The idea in plain words

Train the same network five times from different random starts. Where the data pin down the answer, all five agree. Where they do not, each network
fills the gap in its own way, and they disagree. This separates two situations that look the same in a single softmax output:

* **every member says 50/50**: the pixel itself is ambiguous (*aleatoric*, data uncertainty);
* **members are each sure, but of different classes**: the data did not settle the question (*epistemic*, model uncertainty).

More labelled data can cure the second, not the first.

## Symbols

* $M=5$: the number of members; $p^{(m)}(x)$: the probabilities of member $m$.
* $\bar p(x)=\frac1M\sum_m p^{(m)}(x)$: the ensemble's prediction.
* $H(p)=-\sum_k p_k\ln p_k$: entropy; 0 when one class has everything, $\ln C$ when all classes are equal.
* TU, AU, EU: total, aleatoric and epistemic uncertainty, divided by $\ln C$ so that TU lies in $[0,1]$.

## Why averaging helps

**The average is never worse than the typical member.** The logarithm is concave, so by Jensen's inequality, for every pixel with true class $y$,

$$
-\ln\bar p_y=-\ln\Big(\frac1M\sum_m p^{(m)}_y\Big)\;\le\;\frac1M\sum_m\big(-\ln p^{(m)}_y\big).
$$

The ensemble's log-loss is at most the members' average log-loss. For squared error the gain can be written exactly. Let $e_y$ be the one-hot
vector of the true class and write $p^{(m)}-e_y=(p^{(m)}-\bar p)+(\bar p-e_y)$. Squaring and averaging, the cross term vanishes because the deviations
from the mean sum to zero:

$$
\Vert\bar p-e_y\Vert^2=\frac1M\sum_m\Vert p^{(m)}-e_y\Vert^2-\frac1M\sum_m\Vert p^{(m)}-\bar p\Vert^2 .
$$

*Ensemble error = average error − disagreement.* Members that are good but different help most; identical members help not at all. Neither fact says that the
ensemble beats its *best* member, or that its accuracy must rise.

## Splitting the doubt

### Assumption

Treat "which member is right" as unknown: pick $m$ at random from the $M$ members, then draw the label $Y$ from $p^{(m)}(x)$. In a Bayesian reading, the members stand for
plausible networks given the data. Independent training runs are a practical substitute for draws from a true posterior, not a proven one
(Lakshminarayanan et al., 2017 [14]).

### Derivation

**Step 1.** Without knowing $m$, the label has distribution $\bar p$, so its total uncertainty is $H(\bar p)$.

**Step 2.** If we were told $m$, the remaining uncertainty would be $H(p^{(m)})$; on average $\frac1M\sum_m H(p^{(m)})$. This part stays even with the right network
known, so it belongs to the data.

**Step 3.** The difference is how much knowing the network would tell us about the label. That is the *mutual information* between $Y$ and $m$:

$$
\underbrace{H(\bar p)}_{\text{TU}}=\underbrace{\frac1M\sum_m H\big(p^{(m)}\big)}_{\text{AU}}+\underbrace{I(Y;m\mid x)}_{\text{EU}} .
$$

**Step 4: EU is never negative.** Expand the difference:

$$
\begin{aligned}
H(\bar p)-\frac1M\sum_m H(p^{(m)})&=-\sum_k\Big(\frac1M\sum_m p^{(m)}_k\Big)\ln\bar p_k+\frac1M\sum_m\sum_k p^{(m)}_k\ln p^{(m)}_k\\
&=\frac1M\sum_m\sum_k p^{(m)}_k\ln\frac{p^{(m)}_k}{\bar p_k}=\frac1M\sum_m\mathrm{KL}\big(p^{(m)}\,\Vert\,\bar p\big)\;\ge\;0 .\qquad\blacksquare
\end{aligned}
$$

So **EU is the average distance of the members from their mean**, and it is zero only when all members agree. The split was popularised for active learning by
Houlsby et al. (2011) [52] and for deep models by Depeweg et al. (2018) [15].

**Upper limit.** Mutual information cannot exceed the uncertainty about $m$, which is $\ln M$. For $M=5$ and $C=8$ the normalised EU is at most
$\ln5/\ln8=0.774$, never 1.

## Worked example

$C=8$; the remaining 0.10 is spread evenly over the six other classes.

| Member | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|
| Class 1 | 0.70 | 0.50 | 0.60 | 0.30 | 0.65 | 0.55 |
| Class 2 | 0.20 | 0.40 | 0.30 | 0.60 | 0.25 | 0.35 |
| $H(p^{(m)})/\ln8$ | 0.472 | 0.540 | 0.518 | 0.518 | 0.498 | **AU = 0.509** |
| $\mathrm{KL}(p^{(m)}\Vert\bar p)/\ln 8$ | 0.027 | 0.003 | 0.003 | 0.068 | 0.012 | **EU = 0.023** |

The entropy of the mean is TU $=0.532=0.509+0.023$. Nearly all doubt is aleatoric: each member already hesitates. Member 4 contributes most of the disagreement.

Now let members 1–4 say class 1 with 0.99 and member 5 say class 2 with 0.99. Then TU $=0.270$, AU $=0.036$ and EU $=0.234$. The total is *lower* than before, but
almost all of it is epistemic. This is the pixel where a field visit would pay off.

*Check of the averaging result, class 1 true:* the ensemble's log-loss is $-\ln0.55=0.598$; the members' average is 0.639.

## How to read it

* **High AU, low EU:** mixed pixels, borders, classes that look alike in these bands. A better sensor helps, more labels do not.
* **Low AU, high EU:** the members are sure and contradict each other. Collect reference data here.
* **Both low:** the members agree. That is not proof of being right: five networks trained on the same labels share the same blind spots.

On the maps, a pixel is grey when AU > 0.5, EU > 0.2 or TU > 0.7. These are fixed display thresholds, not statistical limits.

## When it fails

* **Too few members.** With small spread, expand the KL terms to second order: $\text{EU}\approx\frac12\sum_k\operatorname{Var}_m(p_k)/\bar p_k$, up to the factor $1/\ln C$. The
  spread around the *sample* mean is too small by the factor $1-\frac1M$, so with five members EU is about 20% below its many-member value. Compare EU between
  models with equal $M$, not with an absolute scale.
* **Shared errors.** Same data, same architecture, same split: common mistakes cause no disagreement.
* **Over-confident members.** Too small entropies push doubt out of AU, and the split then describes the networks, not nature.
* **No coverage promise.** TU $=0.3$ does not translate into an error rate.

## What the code does

* Members use seeds 43–47 and 25 epochs. The **last-epoch** weights are saved; there is no selection of a best epoch for ensemble members.
* GFNet and ViT members use AdamW, cosine decay and label smoothing 0.05. AlexNet members use Adagrad with their own schedule and plain labels.
* All members see the same training pixels; no resampling is done. For AlexNet the training order is also the same, so its members differ through the initial weights
  and dropout.
* Probabilities are clipped at $10^{-12}$ before the logarithm, and EU is clipped at zero to remove rounding error.

*Code:* `ensemble/model_training_ensembles.ipynb`, `evaluate_homogeneous_ensemble` in `ensemble/model_uncertainty_credal_ensemble.ipynb`. *Sources:* [14], [15], [16], [52].
