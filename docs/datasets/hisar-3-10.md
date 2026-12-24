# 10 · Conformal prediction on DAPM

*Hisar-3, main study*


Notebook: [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Class-wise coverage](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/classwise/) · [DAPM](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/dapm/).*

## What this notebook does

It applies the five conformal methods of notebook `01` (split CP, class-conditional CP, RAPS, clustered CP and RC3P) to the **DAPM classifier's** probabilities instead of the baseline softmax. It uses the same calibration and evaluation pixels and $\alpha = 0.05$.

## Which probabilities are used

For the conformal step DAPM is run **deterministically**:

$$
p(x) = g\big(\mu(f(x))\big),
$$

i.e. the classifier applied to the encoder's mean code, with no latent sampling and no diffusion. Conformal prediction needs one fixed score per pixel and class. The guarantee holds for any fixed predictor, so it carries over unchanged.

For clustered CP, the class prototypes are computed in DAPM's 64-d latent space ($\mu$) instead of in the backbone's penultimate layer.

## Why do this

DAPM's classifier was trained alongside the domain-adversarial encoder of `08`. Its probabilities can therefore be calibrated differently from the baseline's, especially toward unlabelled land cover. Wrapping it in conformal prediction answers a practical question: *at the same 95% guarantee, does the DAPM classifier give smaller sets than the plain backbone?*

*How to compare.* Read split CP in the table below against split CP in the table under notebook `01`. With equal coverage, the smaller average set wins. For AlexNet the DAPM sets are much smaller (1.45 classes against 2.04). For GFNet and ViT they are about the same.

The maths of each method is given under notebook `01`, and the worked examples there apply unchanged.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 11.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.954 / 1.45 | 0.950 / 1.18 | 0.951 / 1.17 |
| RAPS | 0.954 / 1.50 | 0.951 / 1.19 | 0.951 / 1.17 |
| Class-conditional CP | 0.951 / 1.69 | 0.952 / 1.58 | 0.947 / 1.93 |
| Clustered CP | 0.955 / 1.50 | 0.955 / 1.53 | 0.949 / 1.98 |
| RC3P | 0.952 / 1.69 | 0.953 / 1.59 | 0.948 / 1.94 |

