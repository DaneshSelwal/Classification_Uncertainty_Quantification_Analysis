# DAPM: diffusion-based classification

## The idea in plain words

Most classifiers return one answer. DAPM learns to *generate* labels: start from random noise and clean it up, step by step, into a label that fits the pixel. Run it 30 times. If
all runs end at the same class, the model is sure. If runs end at different classes, it is not.

Around this core sits a second idea. The labelled pixels cover only part of the scene. DAPM squeezes labelled and unlabelled pixels into one common description, so that what is learned on the
first carries over to the second.

## Symbols

* $f$: the feature vector of a pixel from the frozen backbone of notebook 00 (32, 512 or 64 numbers).
* $z\in\mathbb R^{64}$: the latent code; $\mu(f),\sigma(f)$: its mean and standard deviation from the encoder.
* $g(z)$: a softmax classifier on the code, used as *guidance*; $D(z)$: the domain discriminator.
* Subscripts $\text{src}$ (source: labelled training pixels) and $\text{tgt}$ (target: 20,000 unlabelled pixels). $t$ is always the time step of stage 2, $1\le t\le T=100$.
* $\beta_t$: noise added at step $t$, rising linearly from $10^{-4}$ to $0.02$; $\alpha_t=1-\beta_t$; $\bar\alpha_t=\alpha_1\alpha_2\cdots\alpha_t$.
* $y_0$: the clean label vector; $y_t$: its noisy version; $\epsilon_\phi$: the network that predicts the noise.

## Stage 1: a common latent space

### Reconstruction with a random code

We want codes that keep the information in $f$ but follow a simple distribution, $z\sim\mathcal N(0,I)$. The likelihood $p(f)=\int p(f\mid z)\,p(z)\,dz$ cannot be computed, so we bound it.
For any distribution $q(z\mid f)$, by Jensen's inequality,

$$
\ln p(f)=\ln E_{q}\Big[\frac{p(f\mid z)\,p(z)}{q(z\mid f)}\Big]\;\ge\;E_q\big[\ln p(f\mid z)\big]-\mathrm{KL}\big(q(z\mid f)\,\Vert\,\mathcal N(0,I)\big).
$$

(Kingma and Welling, 2014 [22].) If $p(f\mid z)$ is Gaussian around the decoder output $\hat f$ with variance $v$, the first term is $-\Vert f-\hat f\Vert^2/(2v)$ plus a constant. Multiplying by $-2v$ gives the loss
$\Vert f-\hat f\Vert^2+2v\,\mathrm{KL}$. The code's weight 0.01 for the KL term is thus the choice $v=0.005$: exact reconstruction matters much more than a tidy code.

**The KL term.** For one coordinate with $q=\mathcal N(\mu,\sigma^2)$,

$$
\mathrm{KL}=E_q\Big[-\tfrac12\ln\sigma^2-\tfrac{(z-\mu)^2}{2\sigma^2}+\tfrac{z^2}{2}\Big]=\tfrac12\big(\mu^2+\sigma^2-1-\ln\sigma^2\big),
$$

using $E_q(z-\mu)^2=\sigma^2$ and $E_q z^2=\mu^2+\sigma^2$. *Example:* $\mu=0.5$, $\sigma^2=0.8$ costs $\frac12(0.25+0.8-1+0.223)=0.137$.

**Sampling.** Writing $z=\mu+\sigma\odot\varepsilon$ with $\varepsilon\sim\mathcal N(0,I)$ puts the randomness outside the network, so gradients can flow through $\mu$ and $\sigma$.

### Making the two domains look alike

The discriminator tries to give 0 for source codes and 1 for target codes. Its loss is
$V=-E_{\text{src}}\ln(1-D(z))-E_{\text{tgt}}\ln D(z)$. For fixed codes with densities $\rho_{\text{src}},\rho_{\text{tgt}}$, minimise at each $z$: the best answer is $D^*=\rho_{\text{tgt}}/(\rho_{\text{src}}+\rho_{\text{tgt}})$, and inserting it gives

$$
V^*=2\ln2-2\,\mathrm{JS}(\rho_{\text{src}}\,\Vert\,\rho_{\text{tgt}}),
$$

where JS is the Jensen–Shannon divergence, zero only when the two densities are equal. The encoder receives the *reversed* gradient (Ganin et al., 2016 [23]): it is pushed to make $V$ large, hence JS small.

**Why this should help.** Ben-David et al. (2010) [53] bound the target error by the source error, plus a measure of how different the domains are, plus the error of the best single
classifier for both. Training lowers the first two. It cannot lower the third: if the scene contains land cover that no labelled class describes, aligning it with a known class is
harmful, and the bound allows for that.

### The full stage-1 loss

$$
\mathcal L_1=\Vert f_{\text{src}}-\hat f_{\text{src}}\Vert^2+\Vert f_{\text{tgt}}-\hat f_{\text{tgt}}\Vert^2+0.01\,(\mathrm{KL}_{\text{src}}+\mathrm{KL}_{\text{tgt}})-\ln g_{y}(z_{\text{src}})+0.2\,V .
$$

## Stage 2: learning to generate labels

### Adding noise

One step is $y_t=\sqrt{\alpha_t}\,y_{t-1}+\sqrt{\beta_t}\,\varepsilon_t$. **Claim:** any step can be reached at once,

$$
y_t=\sqrt{\bar\alpha_t}\;y_0+\sqrt{1-\bar\alpha_t}\;\epsilon,\qquad\epsilon\sim\mathcal N(0,I). \tag{1}
$$

*Proof by induction.* If it holds for $t-1$, then $y_t$ has mean $\sqrt{\alpha_t\bar\alpha_{t-1}}\,y_0=\sqrt{\bar\alpha_t}\,y_0$ and variance
$\alpha_t(1-\bar\alpha_{t-1})+\beta_t=\alpha_t-\bar\alpha_t+1-\alpha_t=1-\bar\alpha_t$. Sums of independent Gaussians are Gaussian. $\blacksquare$

### Removing noise

Going back one step, *if $y_0$ were known*, is a Gaussian problem. Multiply the density of $y_t$ given $y_{t-1}$ by the density of $y_{t-1}$ given $y_0$ and complete the square:

$$
E[y_{t-1}\mid y_t,y_0]=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,y_0+\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,y_t .
$$

Now use (1) to replace $y_0=(y_t-\sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$. The terms in $y_t$ combine, since $\beta_t+\alpha_t(1-\bar\alpha_{t-1})=1-\bar\alpha_t$, and

$$
E[y_{t-1}\mid y_t,y_0]=\frac{1}{\sqrt{\alpha_t}}\Big(y_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\Big). \tag{2}
$$

The only unknown is the noise $\epsilon$. So it is enough to train a network to predict it (Ho et al., 2020 [21]):

$$
\mathcal L_2=\big\Vert\epsilon-\epsilon_\phi(z_{\text{src}},y_t,g(\mu_{\text{src}}),t)\big\Vert^2+0.5\,\big\Vert\epsilon'-\epsilon_\phi(z_{\text{tgt}},y'_t,g(\mu_{\text{tgt}}),t)\big\Vert^2 .
$$

For source pixels $y_0$ is the one-hot label. For target pixels there is no label, and $y_0$ is the guidance $g(\mu_{\text{tgt}})$ itself. Primes mark a second, independent draw of noise.

### Sampling

Start with $y_T\sim\mathcal N(0,I)$ and apply (2) with $\epsilon_\phi$ in place of $\epsilon$, adding noise $\sqrt{\beta_t}\,\xi_t$ at each step except the last. The result $y_0$ is turned into $\operatorname{softmax}(y_0)$. Each of the 30 draws uses a fresh code $z$
and fresh noise; the guidance $g(\mu)$ stays the same.

### What a perfect sampler would do

The squared loss is smallest at the conditional mean of the noise. With that and many small steps, the reverse chain reproduces the distribution of $y_0$ given the conditions. As $y_0$ is one-hot,
**a perfect sampler ends at class $k$ with probability $P(Y=k\mid z,g)$**. The spread of the draws is then exactly the model's uncertainty about the label. This is a statement about the ideal, not a guarantee
for a trained network.

### Worked example: one reverse step

Two classes, $t=50$: $\bar\alpha_{50}=0.777$, $\beta_{50}=0.00995$. The current value is $y_{50}=(1.20,-0.30)$ and the true label is $y_0=(1,0)$.

1. The noise inside $y_{50}$, from (1): $\epsilon=\big(y_{50}-0.882\,y_0\big)/0.472=(0.675,-0.635)$. A perfect network predicts this.
2. Step (2): $\frac{1}{\sqrt{0.99005}}\big(y_{50}-\frac{0.00995}{0.472}\,\epsilon\big)=1.0050\,\big[(1.20,-0.30)-0.0211\,(0.675,-0.635)\big]=(1.192,-0.288)$.
3. Add noise with standard deviation $\sqrt{0.00995}=0.0997$.

Both coordinates moved slightly towards $(1,0)$. A hundred such steps complete the job.

## From draws to a flag: the flip rate

Let $p^{(1)},\dots,p^{(30)}$ be the draws, $\bar p$ their mean and $c_1$ its top class. The **flip rate** is the share of draws whose own top class is not $c_1$. The pixel is *uncertain* when the rate exceeds 0.05, that is,
when at least 2 of 30 draws differ.

**What it estimates.** If $c_1$ is taken as fixed and the draws are independent, the number of flips is binomial with success probability $\phi$, the chance that a new draw changes the decision. The flip rate is an unbiased estimate of $\phi$
with standard error $\sqrt{\phi(1-\phi)/30}$. The chance of being flagged is $1-(1-\phi)^{30}-30\,\phi\,(1-\phi)^{29}$:

| True $\phi$ | 0.01 | 0.03 | 0.05 | 0.10 |
|---|---|---|---|---|
| Chance of a flag | 4% | 23% | 45% | 82% |

So 0.05 is a soft limit. A pixel near it is flagged about half the time, and a second run would flag a somewhat different set of pixels.

**Why not a significance test?** Du and Li compare the draws of the two leading classes with a t-test. Its p-value asks whether the *means* differ. With more draws even a tiny difference becomes significant, so every pixel drifts to "certain". The flip rate has a fixed target
$\phi$, whatever the number of draws. This was fix H15 of the [corrections](../fixes.md).

## How to read the results

**The probabilities from the draws are not ordinary probabilities.** A draw ends near a one-hot vector, and softmax of $(1,0,\dots,0)$ is not $(1,0,\dots,0)$. For $C$ classes its largest entry is $e/(e+C-1)$ and the gap to the others is

$$
\frac{e-1}{e+C-1}\;=\;0.177\quad\text{for }C=8 .
$$

This is the gap a perfectly certain pixel shows when the draws land on the one-hot corners. The "mean top-1/top-2 gap" in Table 10 of the [main study](../datasets/hisar-3-09.md) is 0.139, 0.162 and 0.168. These look like weak margins but are 79%, 92% and 95% of that ceiling. The top class is not
affected, so neither is the flip rate.

**A low flip rate is not a low error rate.** For GFNet and ViT the mean flip rate over the scene is 0.003 and 0.002, while about 10% of held-out labelled pixels are misclassified. For a perfect sampler the two
would be of the same size on the same pixels. The model is far surer than it should be, and the formulas suggest why:

* On target pixels the training label *is* the guidance. The best noise prediction there is an exact function of $g$: the network is taught to return its own first guess, with no spread.
* On source pixels the backbone has already been trained on the same labels, so $g$ is nearly equal to the label, and copying $g$ is again nearly optimal.
* On validation pixels copying fails wherever $g$ is wrong. This fits Table 9, where the loss of GFNet and ViT is 0.158 and 0.141 in training (including the target term) but 0.537 and 0.619 in validation.

Read an *uncertain* flag as a real warning, and the absence of a flag as "the model repeats itself", not as "correct".

## The conformal step (notebook 10)

Notebook 10 does not use the draws. It uses the single vector $p(x)=g(\mu(f(x)))$, the classifier at the mean code, and applies the [conformal methods](classwise.md) to it. Since this is one fixed function of the pixel, the
proof holds unchanged, and with it the 95% target. The diffusion model plays no part in those sets.

## Where the code differs from the paper

Du and Li (2023) [20] designed DAPM to choose which pixels to label next. The code has no such loop. In addition:

* **End point of the noise.** The paper follows CARD (Han et al., 2022 [54]): the noise ends *centred on the classifier's guess*, $\mathcal N(g(x),I)$, and the guess enters formula (1) itself. The code uses plain noise centred on zero, and the
  guess is only an input of the network.
* **A mismatch at the start.** With 100 steps, $\bar\alpha_{100}=0.364$. Formula (1) says that training data at $t=100$ follow $\mathcal N(0.603\,y_0,\;0.636\,I)$, but sampling starts from $\mathcal N(0,I)$. The two differ by a KL divergence of 0.54 for $C=8$. The
  first reverse steps therefore see inputs that are slightly unlike the training inputs. More steps or larger $\beta_t$ would remove this.
* **Unlabelled pixels.** The paper uses a slowly updated teacher and keeps only its confident predictions. The code uses the current classifier's soft output for all target pixels.
* **Discriminator.** The paper also shows it the class prediction; the code shows it only $z$.

## When it fails

* The guidance is wrong and confident: every draw repeats the mistake.
* Unknown land cover is pulled towards a known class by the alignment.
* Few draws: with 30, rates below about 3% cannot be told from zero.
* No coverage guarantee exists for the flip rate, in the paper or here.

*Code:* `dapm/model_training_dapm_full.ipynb`, `sample_dapm_chunk` and `compute_dapm_ttest_uncertainty_chunk` in `dapm/model_uncertainty_dapm_full.ipynb`. *Sources:* [20], [21], [22], [23], [53], [54].
