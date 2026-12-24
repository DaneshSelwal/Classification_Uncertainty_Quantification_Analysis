# Softmax and calibration

## The idea in plain words

A network ends with one raw number per class, called a logit. Softmax turns these numbers into positive values that sum
to one. They look like probabilities, but calling them probabilities is a claim that has to be earned. The claim is
true only if, among all pixels where the model says "80%", about 80% are correct. That property is called
**calibration**.

Everything else in the study starts here. Conformal prediction repairs the consequences of poor calibration, and
ensembles, credal sets and DAPM try to describe the doubt that a single softmax vector hides.

## Symbols

* $z_k(x)$: the logit of class $k$; $z$ is the vector of $C$ logits.
* $p_k(x)$: the softmax output; $\pi_k(x)=P(Y=k\mid X=x)$: the unknown truth.
* $\hat y(x)=\arg\max_k p_k(x)$: the predicted class; $\operatorname{conf}(x)=\max_k p_k(x)$: its confidence.
* $\varepsilon$: the label-smoothing amount, 0.05 for GFNet and ViT.

## From logits to probabilities

$$
p_k(x) = \frac{e^{z_k(x)}}{\sum_{j=1}^{C} e^{z_j(x)}} .
$$

**Why the exponential?** Take the ratio of two classes: the denominator cancels and
$\ln\!\big(p_k/p_j\big)=z_k-z_j$. So logits are *log-odds* measured against each other. Adding one to a logit multiplies
that class's odds by $e\approx 2.72$. Adding the same constant to all logits changes nothing.

*Example.* With $z=(2.0,\,1.0,\,0.1)$ softmax gives $p=(0.659,\,0.242,\,0.099)$. Halving all logits gives
$(0.502,\,0.304,\,0.194)$; doubling them gives $(0.864,\,0.117,\,0.019)$. The order of the classes never changes, but the
confidence does. A network can therefore be equally accurate and yet much too confident, simply because its logits are
too large.

## Why training pushes softmax towards the truth

The networks are trained by minimising cross-entropy, $\ell(p,y)=-\ln p_y$.

**Assumptions.** Pixels are drawn from one distribution, the network is flexible enough, and there are enough data to
reach the minimum of the *expected* loss.

**Step 1.** Fix an input $x$ and average the loss over its possible labels:

$$
\mathbb E\big[-\ln p_Y(x)\mid X=x\big] = -\sum_k \pi_k \ln p_k .
$$

**Step 2.** Add and subtract $\sum_k \pi_k\ln\pi_k$:

$$
-\sum_k \pi_k\ln p_k \;=\; \underbrace{-\sum_k\pi_k\ln\pi_k}_{H(\pi)} \;+\; \underbrace{\sum_k \pi_k\ln\frac{\pi_k}{p_k}}_{\mathrm{KL}(\pi\,\Vert\,p)} .
$$

**Step 3.** The first term does not depend on the network. The second is never negative. To see this, use
$\ln t\le t-1$:

$$
-\mathrm{KL}(\pi\,\Vert\,p)=\sum_k\pi_k\ln\frac{p_k}{\pi_k}\le\sum_k\pi_k\Big(\frac{p_k}{\pi_k}-1\Big)=\sum_k p_k-\sum_k\pi_k = 0,
$$

with equality only when $p=\pi$. $\blacksquare$

So the best possible network outputs the true conditional probabilities. A loss with this property is called a *strictly
proper scoring rule* (Gneiting and Raftery, 2007 [46]). The Brier score, used in the results tables, has it too
([Metrics](metrics.md)).

**What this does not promise.** The argument is about the expected loss, but training uses a finite sample. A network that
can fit every training pixel lowers its training loss further by scaling its logits up, long after accuracy has stopped
improving. The result is over-confidence, observed widely in modern networks (Guo et al., 2017 [35]).

## What label smoothing changes

GFNet and ViT are trained with label smoothing $\varepsilon=0.05$ (Szegedy et al., 2016 [31]). The target for class $k$
becomes $(1-\varepsilon)\,\mathbb 1[y=k]+\varepsilon/C$. AlexNet is trained on the plain labels.

**Derivation.** Averaging the smoothed target over $Y\mid x$ gives
$\pi^{\varepsilon}_k=(1-\varepsilon)\pi_k+\varepsilon/C$. The loss is linear in the target, so steps 1–3 apply with
$\pi^\varepsilon$ in place of $\pi$, and the best output is

$$
p_k = (1-\varepsilon)\,\pi_k + \frac{\varepsilon}{C}.
$$

*Example, $C=8$.* A pixel whose class is certain, $\pi=(1,0,\dots)$, has the ideal output $0.95+0.05/8=0.956$ and not 1.
A pixel with $\pi=(0.7,0.3,0,\dots)$ has the ideal output $(0.671,\,0.291,\,0.006,\dots)$.

Two consequences follow. Smoothing removes the reward for infinite logits, which fights over-confidence. It also means
that a perfectly trained smoothed model is *slightly under-confident on purpose*: by about 0.044 on certain pixels. Part of
a small calibration error can therefore be the smoothing itself.

## What calibration means, exactly

A model is **confidence-calibrated** if

$$
P\big(Y=\hat y(X)\,\big|\,\operatorname{conf}(X)=c\big)=c \quad\text{for every } c .
$$

This is an average over all pixels that share a confidence. It says nothing about a particular field or class. A model can
be calibrated overall and still be over-confident on wheat and under-confident on roads, with the two errors cancelling.

The study measures the gap with the expected calibration error, using 15 bins; its derivation and an example are on the
[Metrics](metrics.md) page. **No recalibration step is applied.** Temperature scaling, for example, is not used: every
later method receives the raw softmax output, cleaned only by clipping to $[0,1]$ and dividing by the row sum.

## How to read it

* Use $\hat y$ for the map, but do not read "0.95" as "wrong once in twenty" without looking at the calibration error.
* Compare confidences *within* one model. A 0.90 from AlexNet and a 0.90 from ViT need not mean the same.
* For an actual error guarantee, use the sets of the [conformal methods](conformal.md).

## When it fails

* **New kinds of land cover.** Softmax must share out 100% among the known classes. A greenhouse in a scene without a
  greenhouse class still gets a class, sometimes with high confidence.
* **Mixed pixels.** $\pi$ itself is spread out. The best model is unsure, and more training will not help.
* **Shift.** Calibration measured on one part of a scene need not hold in another.
* **A single vector cannot say why it is unsure.** $(0.5, 0.5)$ may mean "half wheat, half soil" or "never seen this".
  Separating the two needs [ensembles](ensembles.md).

*Code:* `baseline/model_training.ipynb`. *Sources:* [31], [35], [46].
