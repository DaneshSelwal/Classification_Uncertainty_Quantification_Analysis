# 09 · DAPM uncertainty

*Hisar-3, main study*


Notebook: [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [DAPM](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/dapm/).*

## What this notebook does

It uses the DAPM models from `08` to draw **30 label samples for every pixel of the scene**. It then measures how often the samples disagree with the pixel's consensus class.

## Drawing one sample

For a pixel with backbone features $f$:

1. Encode: $\mu, \sigma = \text{encoder}(f)$ and guidance $g = g(\mu)$.
2. Sample a latent code: $z = \mu + \sigma \odot \varepsilon_z$.
3. Start from pure noise, $y_T \sim \mathcal N(0, I_8)$, and run the reverse diffusion for $t = T, \dots, 1$:

    $$
    y_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big( y_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\phi(z, y_t, g, t) \Big) + \sqrt{\beta_t}\,\xi_t, \qquad \xi_t \sim \mathcal N(0, I) \ (\text{no noise at } t = 1).
    $$

4. Turn the result into probabilities: $p = \operatorname{softmax}(y_0)$.

Repeating this 30 times, with fresh $\varepsilon_z$, $y_T$ and $\xi_t$ each time, gives $p^{(1)},\dots,p^{(30)}$. Two sources of randomness feed the spread: the latent sampling (step 2) and the diffusion noise (step 3).

## From samples to an uncertainty flag: the flip rate

$$
\bar p = \frac{1}{30}\sum_{s} p^{(s)}, \qquad c_1 = \arg\max_k \bar p_k, \qquad
\text{flip rate} = \frac{1}{30}\sum_{s=1}^{30} \mathbb 1\big[\arg\max_k p^{(s)}_k \ne c_1\big].
$$

A pixel is **uncertain** when its flip rate exceeds 0.05, i.e. when more than 1 of the 30 draws picks a different class from the consensus. The notebook also records the gap $\bar p_{c_1} - \bar p_{c_2}$ between the two leading classes.

*Worked example.*

* Pixel A: 30 draws, of which 29 pick Class 4 and 1 picks Class 2. Flip rate $= 1/30 = 0.033 \le 0.05$, so A is **certain**.
* Pixel B: 30 draws, of which 24 pick Class 4 and 6 pick Class 2. Flip rate $= 6/30 = 0.20 > 0.05$, so B is **uncertain**.

The flip rate is a Monte-Carlo estimate of the probability that a fresh draw changes the decision. Unlike a significance test, it does not drift toward "certain" when more samples are drawn.

## What the flag does and does not mean

This is a model-based uncertainty measure, not a conformal set, so it carries **no coverage guarantee**. It is high where the latent code is uncertain (large $\sigma$) or where the label diffusion has more than one plausible end point. Notebook `10` puts DAPM back under a conformal guarantee.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 10.** DAPM with 30 draws per pixel. Accuracy is on labelled pixels; *uncertain* means flip rate > 0.05.</p>

| Backbone | Accuracy | Uncertain pixels | Mean flip rate | Mean top-1/top-2 gap | Mean class accuracy |
|---|---|---|---|---|---|
| AlexNet | 0.869 | 26% | 0.054 | 0.139 | 0.768 |
| GFNet | 0.904 | 1% | 0.003 | 0.162 | 0.867 |
| ViT | 0.905 | 1% | 0.002 | 0.168 | 0.861 |

<figure markdown="span">
  ![Figure 11](../../assets/hisar-3/fig11_dapm_maps.png)
  <figcaption markdown="span">**Figure 11.** DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.</figcaption>
</figure>

