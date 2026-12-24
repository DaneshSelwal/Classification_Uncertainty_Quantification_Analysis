# 08 · DAPM training

*Hisar-3, main study*


Notebook: [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [DAPM](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/dapm/).*

## What this notebook does

It trains **DAPM** (domain-adaptive probabilistic model) on top of each frozen baseline backbone from `00`. DAPM learns a probabilistic latent space and a *diffusion model over class labels*. Notebook `09` can then draw many plausible labels for a pixel instead of a single probability vector.

The **source domain** is the labelled training pixels. The **target domain** is 20,000 unlabelled pixels sampled from the rest of the scene: the background the maps must also classify. Training is done in two stages.

## Stage 1: a variational latent space shared by both domains

The frozen backbone gives a feature vector $f$ (32-d for AlexNet, 512-d for GFNet, 64-d for ViT). Small networks are trained on top of it:

* an **encoder** gives a Gaussian latent code: $q(z\mid f) = \mathcal N\big(\mu(f), \operatorname{diag}\sigma^2(f)\big)$ in 64 dimensions, sampled as $z = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal N(0, I)$;
* two **decoders**, one per domain, reconstruct $f$ from $z$;
* a **classifier** gives $g(z) = \operatorname{softmax}(\cdot)$ over the 8 classes;
* a **domain discriminator** $D(z)$, placed behind a *gradient-reversal layer*, tries to tell source from target.

The loss combines all five parts:

$$
\mathcal L_1 = \underbrace{\Vert f_s - \hat f_s\Vert^2 + \Vert f_t - \hat f_t\Vert^2}_{\text{reconstruction}}
+ 0.01\,\underbrace{\big[\mathrm{KL}_s + \mathrm{KL}_t\big]}_{\text{prior}}
+ \underbrace{\mathrm{CE}\big(y_s, g(z_s)\big)}_{\text{classification}}
+ 0.2\,\underbrace{\big[\mathrm{BCE}(0, D(z_s)) + \mathrm{BCE}(1, D(z_t))\big]}_{\text{domain}},
$$

with $\mathrm{KL} = -\tfrac12 \sum_j \big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big)$.

The gradient-reversal layer flips the sign of the domain gradient on its way back into the encoder. The discriminator learns to separate the domains, while the encoder learns to make them **indistinguishable**. Labelled and unlabelled pixels therefore share one latent space, so what the classifier learned on labelled data carries over to the rest of the scene.

## Stage 2: a diffusion model over labels

The encoder and classifier are frozen. A small network $\varepsilon_\phi$ learns to remove noise from a **label vector**, following the standard denoising-diffusion recipe with $T = 100$ steps and a linear schedule $\beta_t$ from $10^{-4}$ to $0.02$. With $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$:

$$
y_t = \sqrt{\bar\alpha_t}\, y_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon, \qquad
\mathcal L_2 = \big\Vert\varepsilon - \varepsilon_\phi(z,\, y_t,\, g(z),\, t)\big\Vert^2 + 0.5\,\big\Vert\varepsilon' - \varepsilon_\phi(z_t,\, y'_t,\, g(z_t),\, t)\big\Vert^2 .
$$

* For source pixels, $y_0$ is the one-hot true label.
* For target pixels, which have no label, $y_0$ is the classifier's own soft prediction (a pseudo-label), with weight 0.5.
* The network is conditioned on the latent code $z$, the classifier's guess $g(z)$ (the *guidance*) and the step $t$.

*Worked example of the forward process.* Take $y_0 = (0, 0, 0, 1, 0, 0, 0, 0)$ (Class 4).

* At $t = 50$: $\bar\alpha_{50} = 0.777$, so $y_{50} = 0.88\,y_0 + 0.47\,\varepsilon$. The label is still clearly visible.
* At $t = T = 100$: $\bar\alpha_{100} = 0.364$, so $y_{100} = 0.60\,y_0 + 0.80\,\varepsilon$. It is mostly noise, but not entirely.

The network learns to predict the $\varepsilon$ that was added, so it can be run backwards in `09`.

## Settings

* Both stages: 15 epochs, Adam (learning rate $10^{-3}$), batch size 256.
* Backbone weights are frozen; features are computed once and cached.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 9.** DAPM training, last epoch of each stage. Validation accuracy is the stage-1 classifier's on the validation pixels; the diffusion loss is the noise-prediction error.</p>

| Backbone | Feature size | Stage 1 val. accuracy | Stage 1 val. CE | Stage 2 diffusion loss (train / val) |
|---|---|---|---|---|
| AlexNet | 32 | 0.879 | 0.362 | 0.352 / 0.340 |
| GFNet | 512 | 0.940 | 0.301 | 0.158 / 0.537 |
| ViT | 64 | 0.945 | 0.358 | 0.141 / 0.619 |

