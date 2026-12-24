# 06 · Multi-head training

*Hisar-3, main study*


Notebook: [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Multi-head prediction](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/multi-head/).*

## What this notebook does

It retrains each backbone with **$K = 7$ output heads**. The heads share the whole feature extractor and each ends in its own softmax over the 8 classes. Notebooks `07` and `11` treat the 7 heads as 7 cheap ensemble members: they differ only in their last layer, so one forward pass returns 7 predictions.

## Architecture

$$
z = f_\theta(x) \ \ (\text{shared backbone}), \qquad p^{(h)}(x) = \operatorname{softmax}\big(W_h z + b_h\big), \quad h = 1,\dots,7 .
$$

The backbones are multi-head versions of the three families of notebook `00` (an AlexNet-style CNN, a GFNet and a ViT with a class token), built in this notebook with dropout 0.25. They are trained from scratch, not initialised from the `00` weights.

## Training

All heads learn the same labels, and the loss is the sum of the 7 cross-entropies:

$$
\mathcal L = \sum_{h=1}^{7} -\log p^{(h)}_{y}(x).
$$

* Optimisers: Adagrad (learning rate 0.01) for AlexNet; Adam (learning rate $3\times10^{-6}$) for GFNet and ViT; each with a per-model learning-rate schedule.
* Settings: 25 epochs, batch size 256.
* Checkpoint: the one with the best validation accuracy of head 1.

## Why the heads differ

The heads see identical features and identical targets. They differ only because their final weights start from different random values. On clear pixels they converge to the same answer; on ambiguous pixels the small differences in their last layer show up as disagreement. This captures less disagreement than five independently trained networks (`03`), at about a fifth of the cost.

## Example

For one pixel, the seven heads give class-1 probabilities $0.81, 0.78, 0.84, 0.80, 0.79, 0.83, 0.62$. Six heads are close to 0.80; head 7 is less sure. Notebook `07` calibrates each head separately and keeps only the classes that **all** heads accept. A pixel like this one, with one doubtful head, can therefore end up with a larger set.

This notebook only trains models. Their conformal results follow under `07` and `11`.

## Results on Hisar-3

This notebook trains models only; their conformal results are under notebooks 07 and 11. The trained 7-head models are on Hugging Face.

