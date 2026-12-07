# Hisar-3

*Main study* · Multispectral (4 bands), Hisar, Haryana, India

## Key results

* **Classification:** ViT is the most accurate backbone (accuracy 0.904, Cohen's κ 0.876); the three backbones span accuracy 0.782–0.904.
* **Conformal prediction:** 14 of 15 method–backbone combinations reach the 0.95 coverage target (within 0.005); average set sizes range 1.16–2.62 classes out of 8.
* **DAPM:** the share of scene pixels flagged uncertain is 26% (AlexNet), 1% (GFNet), 1% (ViT).

## 1. Study area and reference data

<p class="table-caption" markdown="span">**Table 1.** Dataset and run.</p>

| Item | Value |
|---|---|
| Scene | 1733 × 2647 pixels |
| Spectral bands | 4 |
| Classes | 8 |
| Labelled pixels | 497,400 |
| Run | `CLA06_12_2026_07_16`, 12/12 stages completed, 33.9 h on Kaggle ([`daneshselwal/cla05-12-2026-10-36`](https://www.kaggle.com/code/daneshselwal/cla05-12-2026-10-36), [`daneshselwal/cla06-12-2026-01-45`](https://www.kaggle.com/code/daneshselwal/cla06-12-2026-01-45), [`sujalml/cla05-12-2026-10-38`](https://www.kaggle.com/code/sujalml/cla05-12-2026-10-38), [`sujalml/cla06-12-2026-01-46`](https://www.kaggle.com/code/sujalml/cla06-12-2026-01-46), [`daneshselwal/cla06-12-2026-07-16`](https://www.kaggle.com/code/daneshselwal/cla06-12-2026-07-16)) |

Figure 1 shows the scene and its reference labels. The classes are strongly imbalanced: *Class 7* has 191,125 labelled pixels and *Class 3* only 7,149. Small classes are hard to learn and, under a spatial split, may have few or no pixels in the evaluation set.

<figure markdown="span">
  ![Figure 1](../../assets/hisar-3/fig01_scene.png)
  <figcaption markdown="span">**Figure 1.** The Hisar-3 scene (1733×2647 pixels, 4 bands). (a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, (c) number of labelled pixels in each of the 8 classes. The colours in (c) are the class colours used in every map below.</figcaption>
</figure>

The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, calibration or evaluation; pixels whose input patch would reach into another set are dropped. This avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies below are lower than those usually quoted for this dataset.

## 2. Baseline training

Notebook: [`00_baseline_training.ipynb`](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)

### What this notebook does

It trains the three backbone classifiers that every later notebook builds on: an AlexNet-style CNN, a Global Filter Network (GFNet) and a Vision Transformer with U-Net-style skip connections (ViT). Each model receives a small image patch centred on a pixel and returns a probability for each of the 8 classes.

### Input: from a scene to patches

The scene is a 1733 × 2647 × 4 array. Each band $b$ is stretched to $[0,1]$ with its own 2nd and 98th percentiles:

$$
\tilde x_b = \frac{\operatorname{clip}(x_b,\;P_2(x_b),\;P_{98}(x_b)) - P_2(x_b)}{P_{98}(x_b) - P_2(x_b)} .
$$

A pixel's input is the $9 \times 9 \times 4$ patch around it, with edge padding at the scene border. The patch lets the model see the pixel's neighbourhood: a field edge, a road, or texture.

*Example.* Suppose band 1 has $P_2 = 210$ and $P_{98} = 1410$. A raw value of 810 becomes $(810-210)/1200 = 0.50$. A value of 1600 is first clipped to 1410 and becomes 1.0.

### The spatial split

Neighbouring pixels in a remote-sensing scene are almost copies of each other. With a random pixel split, a test pixel's neighbour is usually in the training set, so accuracy looks better than it is. Every notebook therefore uses the same **spatial block split**:

1. The labelled pixels are grouped into $10 \times 10$-pixel blocks.
2. Whole blocks are assigned to training (60%), validation (15%), calibration (12.5%) or evaluation (12.5%). Blocks are processed from rarest class content to commonest, so each role receives some pixels of every class.
3. A training or validation pixel is dropped if its $9 \times 9$ patch would contain a calibration or evaluation pixel. No information leaks from the held-out pixels into training.

For Hisar-3 this gives 176,021 training, 42,833 validation, 62,188 calibration and 62,188 evaluation pixels. The rest of the 497,400 labelled pixels are dropped by the guard in step 3. "Test" below means calibration plus evaluation, 124,376 pixels.

### The three backbones

| | AlexNet | GFNet | ViT |
|---|---|---|---|
| Feature extractor | 5 convolutions (96, 256, 384, 384, 256 filters, 3×3, ReLU), 2×2 max-pool | the 9×9 patch is cut into 3×3 tokens; 5 global-filter blocks, width 512 | the same 3×3 tokens plus a class token; 12 transformer layers, width 256, 4 attention heads |
| Head | dense layers 4096 → 1024 → 256 → 32 with dropout 0.25 | layer norm, global average pooling | class token → dense layers 512 → 256 → 128 → 64 |
| Output | softmax over 8 classes | softmax over 8 classes | softmax over 8 classes |

**GFNet's global filter** mixes tokens in the frequency domain instead of with attention. For a token grid $X$ (3 × 3 tokens, one channel at a time):

$$
X' = \mathcal{F}^{-1}\!\big[\, W \odot \mathcal{F}[X] \,\big],
$$

where $\mathcal F$ is the 2-D discrete Fourier transform and $W$ is a learned complex filter. Multiplying in frequency space is the same as a circular convolution over the whole grid, so every token sees every other token in a single step.

**ViT's attention** lets each token weigh all the others:

$$
\operatorname{Attention}(Q,K,V) = \operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V .
$$

The U-Net skips add the output of encoder layer $i$ to decoder layer $12-i$. This keeps fine spatial detail that would otherwise fade through 12 layers.

### Training and the metrics reported

The models are trained for 100 epochs with cross-entropy, $\mathcal L = -\log p_{y}(x)$. The checkpoint with the best validation score is kept. Five metrics are then computed on the 124,376 test pixels:

* **Accuracy** and **Cohen's κ**. κ corrects accuracy for agreement expected by chance: $\kappa = (p_o - p_e)/(1-p_e)$, where $p_o$ is the observed accuracy and $p_e = \sum_k p_k^{\text{true}}\, p_k^{\text{pred}}$.
* **Macro F1**: the F1 score of each class, averaged without weighting by class size. Small classes therefore count as much as large ones.
* **Negative log-likelihood**: $\text{NLL} = -\frac1n\sum_i \log p_{y_i}(x_i)$. It heavily penalises confident mistakes.
* **Brier score**: $\frac1n\sum_i\sum_k (p_k(x_i) - \mathbb 1[y_i=k])^2$, the squared distance between the probability vector and the one-hot truth.
* **Expected calibration error (ECE)** with 15 equal-width confidence bins $B_m$: $\text{ECE} = \sum_m \frac{|B_m|}{n}\,\big|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\big|$.

*Worked example (ECE).* Suppose 1,000 pixels fall in the confidence bin $[0.80, 0.87)$, their mean confidence is 0.83 and 760 of them are correct. Their gap is $|0.76 - 0.83| = 0.07$. If they are 10% of all test pixels, they add $0.10 \times 0.07 = 0.007$ to the ECE. A model with ECE 0.035, as ViT has here, is on average 3.5 percentage points away from its stated confidence.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 2.** Baseline classification on held-out pixels (higher is better for the first three columns, lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.</p>

| Backbone | Accuracy | Macro F1 | Cohen's κ | NLL | Brier | ECE |
|---|---|---|---|---|---|---|
| AlexNet | 0.782 | 0.621 | 0.723 | 1.257 | 0.382 | 0.173 |
| GFNet | 0.903 | 0.857 | 0.875 | 0.387 | 0.165 | 0.048 |
| ViT | 0.904 | 0.865 | 0.876 | 0.397 | 0.163 | 0.035 |

<figure markdown="span">
  ![Figure 2](../../assets/hisar-3/fig02_classification_maps.png)
  <figcaption markdown="span">**Figure 2.** Full-scene classification maps of the three baseline backbones next to the reference labels. Every pixel of the scene is classified, including the unlabelled (black) background, so the maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.</figcaption>
</figure>

Figure 3 counts the pixels each backbone assigns to every class. Differences between the bars show where the backbones disagree about the land cover of the unlabelled parts of the scene.

<figure markdown="span">
  ![Figure 3](../../assets/hisar-3/fig03_class_area.png)
  <figcaption markdown="span">**Figure 3.** How many of the scene's pixels each backbone assigns to every class, counted on the maps above (bars), against the number of labelled reference pixels of that class (black ticks). The bars are larger than the ticks because the maps also cover the unlabelled background.</figcaption>
</figure>

## 3. Conformal prediction

Notebook: [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)

### What this notebook does

A classifier's softmax output says "0.83 for class 4", but nothing guarantees that 0.83 is right. Conformal prediction turns any trained model into a set predictor $C(x) \subseteq \lbrace1,\dots,8\rbrace$ with a guarantee: for a new pixel,

$$
\Pr\big(y \in C(x)\big) \;\ge\; 1 - \alpha, \qquad \alpha = 0.05 .
$$

This holds whatever the model, as long as calibration and test pixels are *exchangeable*, meaning their order carries no information. The notebook loads the three baseline models from `00` and compares five conformal methods. All five use the same 62,188 calibration pixels and are scored on the same 62,188 evaluation pixels.

### The general recipe

1. Choose a **non-conformity score** $s(x, y)$: large when label $y$ looks unlikely for pixel $x$.
2. Compute it on each calibration pixel with its true label: $s_i = s(x_i, y_i)$, for $i = 1,\dots,n$.
3. Take the conservative empirical quantile:
   $$
   \hat q = s_{(k)}, \qquad k = \big\lceil (n+1)(1-\alpha) \big\rceil ,
   $$
   where $s_{(k)}$ is the $k$-th smallest score. If $k > n$, then $\hat q = +\infty$ and every class is kept.
4. For a new pixel, keep every class that scores below the threshold: $C(x) = \lbrace\, y : s(x,y) \le \hat q \,\rbrace$.

With $n = 62{,}188$: $k = \lceil 62{,}189 \times 0.95 \rceil = 59{,}080$. So $\hat q$ is the 59,080-th smallest of the 62,188 calibration scores.

**Why it works.** The test score is exchangeable with the $n$ calibration scores. Its rank among all $n+1$ scores is therefore uniformly distributed, so it falls at or below position $k$ with probability $k/(n+1) \ge 1-\alpha$.

### Method 1: split conformal prediction (split CP)

$$
s(x,y) = 1 - p_y(x), \qquad C(x) = \lbrace\, y : p_y(x) \ge 1 - \hat q \,\rbrace.
$$

*Worked example.* Suppose the 59,080-th smallest calibration score is $\hat q = 0.70$, so a class is kept if $p_y \ge 0.30$.

* Pixel A has $p = (0.62, 0.31, 0.04, \dots)$. Classes 1 and 2 pass, so $C = \lbrace1, 2\rbrace$: the model cannot reliably separate them.
* Pixel B has $p = (0.97, 0.02, \dots)$. Only class 1 passes, so $C = \lbrace1\rbrace$, a confident single-class set.

A single $\hat q$ is shared by all classes. The guarantee is therefore *on average over pixels*: a small, hard class can fall below 95% while large easy classes push the average above it.

### Method 2: class-conditional CP

A separate threshold is computed for each class $c$, using only the calibration pixels whose true label is $c$:

$$
\hat q_c = \text{quantile of } \lbrace\, 1 - p_c(x_i) : y_i = c \,\rbrace, \qquad C(x) = \lbrace\, c : p_c(x) \ge 1 - \hat q_c \,\rbrace.
$$

Coverage now holds *within every class*: $\Pr(y \in C(x) \mid y = c) \ge 0.95$. The cost is larger sets, because a hard class receives a lenient threshold.

*Example.* Suppose Class 3 has only a few hundred calibration pixels and the model often gives them $p_3 \approx 0.10$. Its threshold becomes $1 - \hat q_3 \approx 0.05$, so class 3 is added to many sets. This is why the class-conditional set sizes in the table below are larger than split CP's.

### Method 3: RAPS (regularised adaptive prediction sets)

Sort the classes by probability, $p_{(1)} \ge p_{(2)} \ge \dots$, and let $r(y)$ be the rank of label $y$. The score is

$$
s(x,y,u) = \sum_{j < r(y)} p_{(j)} \;+\; u\,p_y \;+\; \lambda\,\big(r(y) - k_{\text{reg}}\big)^+, \qquad u \sim U(0,1),
$$

with $\lambda = 0.01$ and $k_{\text{reg}} = 1$. The first term is the probability mass ranked above $y$. The random $u\,p_y$ term breaks ties, so coverage is exactly $1-\alpha$ rather than above it. The penalty makes deep ranks costly, which discourages long sets of improbable classes.

*Worked example.* Take $p_{(1..3)} = (0.60, 0.30, 0.06)$, $u = 0.5$ and $\hat q = 0.85$:

* rank 1: $0 + 0.5 \times 0.60 + 0 = 0.30 \le 0.85$, kept;
* rank 2: $0.60 + 0.5 \times 0.30 + 0.01 \times 1 = 0.76 \le 0.85$, kept;
* rank 3: $0.90 + 0.5 \times 0.06 + 0.01 \times 2 = 0.95 > 0.85$, dropped.

So $C = \lbrace(1), (2)\rbrace$.

### Method 4: clustered CP

Class-conditional CP is data-hungry: rare classes get noisy thresholds. Clustered CP pools classes that *behave alike* and computes one threshold per pool:

1. Split the calibration set into two random halves.
2. On the first half, embed each pixel with the model's penultimate layer and average the embeddings per class. This gives one prototype vector per class.
3. Group the 8 prototypes into $k = 4$ clusters with k-means.
4. On the second half, compute one split-CP threshold per cluster from the pixels whose true class belongs to it. Each class uses its cluster's threshold.

Using separate halves for clustering and calibration keeps the coverage guarantee valid.

### Method 5: RC3P (rank-calibrated class-conditional CP)

RC3P keeps class-conditional coverage but shrinks the sets by also limiting **ranks**. From the calibration data it measures, for each class $c$, the top-$k$ error $\varepsilon_c(k)$: how often the true class $c$ is not among the model's top $k$. It then searches for per-class rank limits $k_c$ and thresholds such that

$$
C(x) = \lbrace\, c : p_c(x) \ge 1 - \hat q_c \ \text{ and } \ \operatorname{rank}_x(c) \le k_c \,\rbrace
$$

still has per-class coverage of at least $1-\alpha$. Among the candidates it keeps the one with the smallest average set size. The class-level significance level is tightened to $\alpha - 0.1/\sqrt{n/C}$, here $0.05 - 0.1/\sqrt{62188/8} = 0.0489$, to absorb the error made when estimating $\varepsilon_c(k)$.

### How the results are read

* **Coverage**: the fraction of evaluation pixels whose set contains the true class. The target is 0.95; small deviations are sampling noise.
* **Average set size**: how many classes a set contains on average. Coverage only matters if the sets are small; a set of all 8 classes always covers.
* **Singleton rate**: the share of sets with exactly one class, i.e. confident predictions.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.947 / 2.04 | 0.946 / 1.20 | 0.949 / 1.16 |
| RAPS | 0.950 / 2.15 | 0.947 / 1.23 | 0.950 / 1.20 |
| Class-conditional CP | 0.946 / 2.62 | 0.946 / 1.83 | 0.948 / 2.53 |
| Clustered CP | 0.953 / 2.41 | 0.944 / 1.24 | 0.948 / 2.16 |
| RC3P | 0.947 / 2.61 | 0.947 / 1.60 | 0.951 / 2.38 |

<figure markdown="span">
  ![Figure 4](../../assets/hisar-3/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 1.2 classes per pixel on average, the other backbones 2.0 (AlexNet), 1.2 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/hisar-3/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene.

<figure markdown="span">
  ![Figure 6](../../assets/hisar-3/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.</figcaption>
</figure>

## 4. Spatially-aware conformal prediction (SACP)

Notebook: [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)

### What this notebook does

Split CP judges every pixel alone, but land cover comes in fields: a pixel's neighbours usually share its class. **Spatially-aware conformal prediction (SACP)** blends each pixel's conformal score with its neighbours' scores before thresholding. An isolated noisy pixel is then pulled toward its field's consensus. The notebook uses the baseline models and repeats the whole procedure for windows of 3×3, 5×5, 7×7 and 9×9 pixels.

### Step 1: an adaptive score for every pixel and class (APS)

The model is run on **every pixel of the scene**, not only the labelled ones. For each pixel, the classes are sorted by probability, and the APS score of a class is the probability mass ranked above it plus a random share of its own:

$$
S(x, y) = \sum_{j < r(y)} p_{(j)}(x) \;+\; u\,p_y(x), \qquad u \sim U(0,1).
$$

This is RAPS from notebook `01` without the rank penalty. A class the model ranks first scores low; a class behind a lot of probability mass scores high.

### Step 2: spatial smoothing

For each class channel, the score map is blended with the mean of the surrounding $w \times w$ window, excluding the centre pixel:

$$
\tilde S(i,j,y) = (1-\lambda)\,S(i,j,y) \;+\; \lambda\,\frac{1}{w^2-1}\sum_{(a,b) \in N_w(i,j)} S(a,b,y), \qquad \lambda = 0.5 .
$$

The smoothing is done once ($k = 1$). It uses predictions only, never labels, so calibration and evaluation pixels are treated identically and the conformal guarantee still holds.

### Step 3: calibrate and predict as usual

$$
\hat q = \tilde S_{(k)} \text{ over the calibration pixels' true labels}, \qquad C(i,j) = \lbrace\, y : \tilde S(i,j,y) \le \hat q \,\rbrace.
$$

### Worked example

Take a pixel at a field edge, with $w = 3$ and $\hat q = 0.88$. On its own, the model is unsure:

* $S(\text{Class 4}) = 0.30$ and $S(\text{Class 2}) = 0.92$.
* Its 8 neighbours lie inside the Class-4 field and are confident, with mean scores 0.10 for Class 4 and 0.97 for Class 2.

After smoothing:

* Class 4: $\tilde S = 0.5 \times 0.30 + 0.5 \times 0.10 = 0.20 \le 0.88$, kept.
* Class 2: $\tilde S = 0.5 \times 0.92 + 0.5 \times 0.97 = 0.945 > 0.88$, dropped.

The set is $\lbrace4\rbrace$, a single class, whereas the pixel on its own might have kept both.

The reverse also happens. A confident pixel surrounded by confused neighbours inherits some of their doubt. Smoothing therefore sharpens field interiors and widens sets along real boundaries.

### Choosing the window

Larger windows average more neighbours: sets shrink inside fields, but more of a field edge is mixed with the next field. The sweep over $w \in \lbrace3, 5, 7, 9\rbrace$ shows this trade-off. The run also records the threshold $\hat q$ for each window: for ViT it falls from 0.911 (3×3) to 0.851 (9×9), because smoothing lowers the scores of true classes.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 4.** SACP: coverage / average set size per window size.</p>

| Backbone | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|
| AlexNet | 0.944 / 1.98 | 0.941 / 1.86 | 0.938 / 1.78 | 0.937 / 1.72 |
| GFNet | 0.947 / 1.16 | 0.949 / 1.14 | 0.949 / 1.12 | 0.948 / 1.11 |
| ViT | 0.951 / 1.14 | 0.952 / 1.12 | 0.952 / 1.10 | 0.952 / 1.09 |

<figure markdown="span">
  ![Figure 7](../../assets/hisar-3/fig07_sacp_windows.png)
  <figcaption markdown="span">**Figure 7.** Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one backbone; the dashed line is the target coverage.</figcaption>
</figure>

## 5. Deep ensembles

Notebook: [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)

### What this notebook does

It trains a **deep ensemble**: $M = 5$ copies of each backbone, identical except for their random seed (43–47). The seed changes the initial weights and the training order. Different members end in different minima of the loss, so they agree on easy pixels and disagree where the data does not pin down the answer. That disagreement is the raw material for the credal methods in notebooks `04` and `05`.

### Training settings

Each member is trained for up to 25 epochs with:

* AdamW (learning rate $3\times10^{-4}$, weight decay $10^{-4}$, gradient clipping at norm 1.0) and a cosine-decay schedule;
* cross-entropy with label smoothing 0.05, where the target for the true class is $0.95 + 0.05/8$ instead of 1. This keeps members from becoming over-confident.

The best checkpoint is selected on the validation split. AlexNet is trained with its own legacy learning-rate schedule.

### The ensemble prediction and its uncertainty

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

### Worked example

Five members predict a pixel (only the two leading classes shown; the remaining 0.10 is spread over the other six classes):

| Member | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|
| Class 1 | 0.70 | 0.50 | 0.60 | 0.30 | 0.65 | 0.55 |
| Class 2 | 0.20 | 0.40 | 0.30 | 0.60 | 0.25 | 0.35 |

This gives total uncertainty $\text{TU} = H(\bar p)/\log 8 = 0.523$ and aleatoric uncertainty $\text{AU} = 0.500$, so epistemic uncertainty is $\text{EU} = 0.023$. Most of the doubt is aleatoric: every member already hesitates between the two classes. If instead member 4 had said Class 2 with 0.99 and the others Class 1 with 0.99, AU would be near 0 and nearly all uncertainty would be epistemic.

The table below lists the 15 trained members, so the spread between seeds can be seen directly.

### Results on Hisar-3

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

## 6. CREDIT: credal distillation

Notebook: [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)

### What this notebook does

A deep ensemble needs five forward passes per pixel. **CREDIT** (credal evidential distillation) trains a single *student* network to reproduce, in one pass, what the five-member ensemble from `03` knows. That includes how much the members disagree.

### Step 1: teacher targets from the ensemble

For every training pixel the five teachers' outputs $p^{(1..5)}$ are summarised into four targets:

$$
p^\star = \frac15\sum_m p^{(m)}, \qquad
p^{\text{low}}_k = \min_m p^{(m)}_k, \qquad
\Delta_k = \max_m p^{(m)}_k - \min_m p^{(m)}_k, \qquad
a = \frac{1}{5\log 8}\sum_m H\big(p^{(m)}\big).
$$

$[p^{\text{low}}_k,\; p^{\text{low}}_k + \Delta_k]$ is the interval of probabilities the ensemble gives class $k$, a *credal interval*. $a$ is the ensemble's aleatoric uncertainty (see notebook `03`).

### Step 2: the student

The backbone's penultimate layer feeds four output heads:

| Head | Activation | Learns | Loss |
|---|---|---|---|
| $\hat p^\star$ | softmax (8) | ensemble mean | KL divergence, weight 1.0 |
| $\hat p^{\text{low}}$ | sigmoid (8) | lower bounds | squared error, weight 0.5 |
| $\hat \Delta$ | sigmoid (8) | interval widths | squared error, weight 0.5 |
| $\hat a$ | sigmoid (1) | aleatoric uncertainty | squared error, weight 0.5 |

$$
\mathcal L = \mathrm{KL}\big(p^\star \,\Vert\, \hat p^\star\big) + 0.5\,\Vert p^{\text{low}} - \hat p^{\text{low}}\Vert^2 + 0.5\,\Vert\Delta - \hat\Delta\Vert^2 + 0.5\,(a - \hat a)^2 .
$$

### Step 3: uncertainty and credal sets from one forward pass

$$
\text{TU} = \frac{H(\hat p^\star)}{\log 8}, \qquad \text{AU} = \min(\hat a,\ \text{TU}), \qquad \text{EU} = \text{TU} - \text{AU}.
$$

The predicted intervals $[\ell_k, u_k] = [\hat p^{\text{low}}_k,\ \min(1, \hat p^{\text{low}}_k + \hat\Delta_k)]$ define a **credal set** by *interval dominance*. Class $k$ is excluded only if some other class is certainly more probable:

$$
C(x) = \lbrace\, k : u_k(x) \ge \max_j \ell_j(x) \,\rbrace.
$$

### Worked example

Use the five members from the example in `03`. The class-1 interval is $[0.30, 0.70]$, the class-2 interval is $[0.20, 0.60]$, and every other class has an upper bound of at most 0.04.

* The largest lower bound is $\max_j \ell_j = 0.30$ (class 1).
* Class 2: $u_2 = 0.60 \ge 0.30$, so it stays.
* Every other class: $u_k \le 0.04 < 0.30$, so it is dropped.

The credal set is $\lbrace1, 2\rbrace$. If the members had agreed, for example class 1 in $[0.80, 0.85]$ and class 2 in $[0.10, 0.15]$, class 2's upper bound 0.15 would fall below 0.80, giving the single-class set $\lbrace1\rbrace$.

### What a credal set does and does not promise

A credal set reflects the ensemble's disagreement. It is **not** calibrated against held-out data, so unlike the conformal sets of `01` it has **no coverage guarantee**. Its coverage is measured on the evaluation pixels and reported for comparison.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 6.** CREDIT students on held-out pixels. AU, EU and TU are mean normalised uncertainties; the credal sets have **no coverage guarantee**.</p>

| Backbone | Accuracy | Cohen's κ | ECE | AU | EU | TU | Credal coverage | Avg set size |
|---|---|---|---|---|---|---|---|---|
| AlexNet | 0.768 | 0.696 | 0.115 | 0.185 | 0.030 | 0.215 | 0.830 | 1.55 |
| GFNet | 0.786 | 0.718 | 0.147 | 0.017 | 0.089 | 0.106 | 0.785 | 1.00 |
| ViT | 0.759 | 0.674 | 0.104 | 0.126 | 0.141 | 0.267 | 0.756 | 1.00 |

For GFNet and ViT the students' credal sets are almost always a single class (average size 1.00), so their coverage is close to their accuracy. The students are also clearly less accurate than the ensemble members they imitate (Table above: about 0.91 for GFNet and 0.90 for ViT), and they predict very narrow intervals: in this run, distillation lost most of the members' disagreement. Compare with CreDE below, which uses the members themselves.

## 7. CreDE: credal deep ensemble

Notebook: [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)

### What this notebook does

**CreDE** (credal deep ensemble) builds credal sets and the uncertainty decomposition directly from the five ensemble members of notebook `03`. Nothing new is trained. CREDIT (`04`) *learns* to imitate the ensemble; CreDE *is* the ensemble. Comparing the two shows how much is lost by distillation.

### The maths

For each pixel, with members $p^{(1..5)}$:

$$
\ell_k = \min_m p^{(m)}_k, \qquad u_k = \max_m p^{(m)}_k, \qquad C(x) = \lbrace\, k : u_k \ge \max_j \ell_j \,\rbrace,
$$

$$
\text{TU} = \frac{H(\bar p)}{\log 8}, \qquad
\text{AU} = \frac{1}{5\log 8}\sum_m H\big(p^{(m)}\big), \qquad
\text{EU} = \text{TU} - \text{AU} \ \ (\text{the mutual information between prediction and member}).
$$

The predicted class is $\arg\max_k \bar p_k$. The worked example under notebook `03` applies here unchanged: TU 0.523, AU 0.500, EU 0.023, credal set $\lbrace1, 2\rbrace$.

### Mapping the whole scene

The members are run on every pixel of the 1733 × 2647 scene, in strips of 50 rows to limit memory. This produces maps of the predicted class and of AU, EU and TU, shown in the figure below. High-EU areas are where the members disagree. They point to land cover that the training blocks did not represent well, and are where more reference data would help most.

### Reading the results

The coverage of a credal set depends on how much the members disagree:

* If they agree on a wrong class, the set is a confident single wrong class.
* If they disagree, the set grows.

The coverage therefore tracks the ensemble's accuracy rather than a fixed target.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 7.** CreDE on held-out pixels: mean normalised uncertainties and the credal sets (interval dominance, **no coverage guarantee**).</p>

| Backbone | AU | EU | TU | Credal coverage | Avg set size |
|---|---|---|---|---|---|
| AlexNet | 0.212 | 0.037 | 0.249 | 0.830 | 1.23 |
| GFNet | 0.089 | 0.052 | 0.141 | 0.947 | 1.16 |
| ViT | 0.179 | 0.079 | 0.258 | 0.956 | 1.28 |

<figure markdown="span">
  ![Figure 8](../../assets/hisar-3/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 8.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

## 8. Multi-head training

Notebook: [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)

### What this notebook does

It retrains each backbone with **$K = 7$ output heads**. The heads share the whole feature extractor and each ends in its own softmax over the 8 classes. Notebooks `07` and `11` treat the 7 heads as 7 cheap ensemble members: they differ only in their last layer, so one forward pass returns 7 predictions.

### Architecture

$$
z = f_\theta(x) \ \ (\text{shared backbone}), \qquad p^{(h)}(x) = \operatorname{softmax}\big(W_h z + b_h\big), \quad h = 1,\dots,7 .
$$

The backbones are multi-head versions of the three families of notebook `00` (an AlexNet-style CNN, a GFNet and a ViT with a class token), built in this notebook with dropout 0.25. They are trained from scratch, not initialised from the `00` weights.

### Training

All heads learn the same labels, and the loss is the sum of the 7 cross-entropies:

$$
\mathcal L = \sum_{h=1}^{7} -\log p^{(h)}_{y}(x).
$$

* Optimisers: Adagrad (learning rate 0.01) for AlexNet; Adam (learning rate $3\times10^{-6}$) for GFNet and ViT; each with a per-model learning-rate schedule.
* Settings: 25 epochs, batch size 256.
* Checkpoint: the one with the best validation accuracy of head 1.

### Why the heads differ

The heads see identical features and identical targets. They differ only because their final weights start from different random values. On clear pixels they converge to the same answer; on ambiguous pixels the small differences in their last layer show up as disagreement. This captures less disagreement than five independently trained networks (`03`), at about a fifth of the cost.

### Example

For one pixel, the seven heads give class-1 probabilities $0.81, 0.78, 0.84, 0.80, 0.79, 0.83, 0.62$. Six heads are close to 0.80; head 7 is less sure. Notebook `07` calibrates each head separately and keeps only the classes that **all** heads accept. A pixel like this one, with one doubtful head, can therefore end up with a larger set.

This notebook only trains models. Their conformal results follow under `07` and `11`.

### Results on Hisar-3

This notebook trains models only; their conformal results are under notebooks 07 and 11. The trained 7-head models are on Hugging Face.

## 9. Multi-head conformal prediction (Multi-CP)

Notebook: [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)

### What this notebook does

It applies conformal prediction to the 7-head models from `06`. Each head gives its own conformal set, and the final set keeps only the classes that **every** head accepts. Two score functions are compared, RAPS and SAPS.

### The joint set and the Bonferroni correction

If each of 7 heads were calibrated at $\alpha = 0.05$, each would miss the true class 5% of the time, and the intersection could miss it up to $7 \times 5\% = 35\%$ of the time. To keep the joint guarantee, each head is calibrated at $\alpha / K$:

$$
\hat q_h = \text{conformal quantile of head } h\text{'s calibration scores at level } \alpha/7 = 0.00714,
$$

$$
C(x) = \bigcap_{h=1}^{7} \lbrace\, y : s_h(x,y) \le \hat q_h \,\rbrace.
$$

The union bound then gives

$$
\Pr\big(y \notin C(x)\big) \;\le\; \sum_{h=1}^7 \Pr\big(y \notin C_h(x)\big) \;\le\; 7 \cdot \frac{\alpha}{7} = \alpha .
$$

So the joint set covers the true class at least 95% of the time.

*Worked example.* 5% of the 62,188 calibration pixels (3,109) are set aside, which leaves $n = 59{,}079$ for calibration. Each head's threshold is the $\lceil 59{,}080 \times (1 - 0.05/7) \rceil = 58{,}658$-th smallest of its scores, i.e. the 99.29th percentile instead of the 95th. Each head's set is wider than a 95% set would be. The intersection then removes classes that any head rejects.

### Score functions

* **RAPS**: as in notebook `01`, the probability mass above the class, a randomised share of its own probability, and a rank penalty.
* **SAPS** (sorted adaptive prediction sets) keeps only the top probability and replaces the rest by a rank term:
  $$
  s(x,y,u) = \begin{cases} u \cdot p_{(1)}(x) & r(y) = 1 \\ p_{(1)}(x) + \lambda\,\big(r(y) - 2 + u\big) & r(y) \ge 2 \end{cases}
  $$
  This is the definition of Huang et al. (2024); the notebook computes it with the Multi-CP reference code it imports. Because SAPS ignores the exact values of the lower probabilities, which are often poorly calibrated, its sets depend more on rank.

Scores are rounded to 4 decimals before calibration, following the Multi-CP reference implementation that the notebook imports.

### The coverage–size trade-off

Calibrating each head at 99.3% instead of 95% is conservative. Coverage typically ends near 0.985–0.99 instead of 0.95, and the sets are larger than single-head split CP. That is the price of the joint guarantee across 7 heads. The notebook also sweeps $K = 1,\dots,7$ to show how coverage and set size change as heads are added.

### The uncertainty map

Every pixel of the scene gets a joint set. A pixel is marked uncertain if its set size is at or above the 90th percentile of set sizes over the scene. Many pixels share the same integer set size, so when the 90th percentile equals a common size, far more than 10% of pixels can be marked. This is why the uncertain shares in the table vary so much (16%–65%).

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 8.** Multi-CP (7 heads, Bonferroni) on held-out pixels; the last column is the share of scene pixels marked uncertain by the 90th-percentile rule.</p>

| Backbone | Score | Coverage | Avg set size | Uncertain pixels |
|---|---|---|---|---|
| AlexNet | RAPS | 0.985 | 4.80 | 65% |
| AlexNet | SAPS | 0.987 | 4.88 | 25% |
| GFNet | RAPS | 0.985 | 3.16 | 16% |
| GFNet | SAPS | 0.991 | 3.91 | 29% |
| ViT | RAPS | 0.988 | 3.69 | 43% |
| ViT | SAPS | 0.991 | 4.16 | 29% |

<figure markdown="span">
  ![Figure 9](../../assets/hisar-3/fig08_multicp_maps.png)
  <figcaption markdown="span">**Figure 9.** Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set holds more than one class are grey.</figcaption>
</figure>

<figure markdown="span">
  ![Figure 10](../../assets/hisar-3/fig09_multicp_pixel_counts.png)
  <figcaption markdown="span">**Figure 10.** Pixel counts read from the maps above: for each class, the pixels confidently assigned to it by each backbone, and (last group) the pixels left uncertain.</figcaption>
</figure>

## 10. DAPM training

Notebook: [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)

### What this notebook does

It trains **DAPM** (domain-adaptive probabilistic model) on top of each frozen baseline backbone from `00`. DAPM learns a probabilistic latent space and a *diffusion model over class labels*. Notebook `09` can then draw many plausible labels for a pixel instead of a single probability vector.

The **source domain** is the labelled training pixels. The **target domain** is 20,000 unlabelled pixels sampled from the rest of the scene: the background the maps must also classify. Training is done in two stages.

### Stage 1: a variational latent space shared by both domains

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

### Stage 2: a diffusion model over labels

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

### Settings

* Both stages: 15 epochs, Adam (learning rate $10^{-3}$), batch size 256.
* Backbone weights are frozen; features are computed once and cached.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 9.** DAPM training, last epoch of each stage. Validation accuracy is the stage-1 classifier's on the validation pixels; the diffusion loss is the noise-prediction error.</p>

| Backbone | Feature size | Stage 1 val. accuracy | Stage 1 val. CE | Stage 2 diffusion loss (train / val) |
|---|---|---|---|---|
| AlexNet | 32 | 0.879 | 0.362 | 0.352 / 0.340 |
| GFNet | 512 | 0.940 | 0.301 | 0.158 / 0.537 |
| ViT | 64 | 0.945 | 0.358 | 0.141 / 0.619 |

## 11. DAPM uncertainty

Notebook: [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)

### What this notebook does

It uses the DAPM models from `08` to draw **30 label samples for every pixel of the scene**. It then measures how often the samples disagree with the pixel's consensus class.

### Drawing one sample

For a pixel with backbone features $f$:

1. Encode: $\mu, \sigma = \text{encoder}(f)$ and guidance $g = g(\mu)$.
2. Sample a latent code: $z = \mu + \sigma \odot \varepsilon_z$.
3. Start from pure noise, $y_T \sim \mathcal N(0, I_8)$, and run the reverse diffusion for $t = T, \dots, 1$:
   $$
   y_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big( y_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\phi(z, y_t, g, t) \Big) + \sqrt{\beta_t}\,\xi_t, \qquad \xi_t \sim \mathcal N(0, I) \ (\text{no noise at } t = 1).
   $$
4. Turn the result into probabilities: $p = \operatorname{softmax}(y_0)$.

Repeating this 30 times, with fresh $\varepsilon_z$, $y_T$ and $\xi_t$ each time, gives $p^{(1)},\dots,p^{(30)}$. Two sources of randomness feed the spread: the latent sampling (step 2) and the diffusion noise (step 3).

### From samples to an uncertainty flag: the flip rate

$$
\bar p = \frac{1}{30}\sum_{s} p^{(s)}, \qquad c_1 = \arg\max_k \bar p_k, \qquad
\text{flip rate} = \frac{1}{30}\sum_{s=1}^{30} \mathbb 1\big[\arg\max_k p^{(s)}_k \ne c_1\big].
$$

A pixel is **uncertain** when its flip rate exceeds 0.05, i.e. when more than 1 of the 30 draws picks a different class from the consensus. The notebook also records the gap $\bar p_{c_1} - \bar p_{c_2}$ between the two leading classes.

*Worked example.*

* Pixel A: 30 draws, of which 29 pick Class 4 and 1 picks Class 2. Flip rate $= 1/30 = 0.033 \le 0.05$, so A is **certain**.
* Pixel B: 30 draws, of which 24 pick Class 4 and 6 pick Class 2. Flip rate $= 6/30 = 0.20 > 0.05$, so B is **uncertain**.

The flip rate is a Monte-Carlo estimate of the probability that a fresh draw changes the decision. Unlike a significance test, it does not drift toward "certain" when more samples are drawn.

### What the flag does and does not mean

This is a model-based uncertainty measure, not a conformal set, so it carries **no coverage guarantee**. It is high where the latent code is uncertain (large $\sigma$) or where the label diffusion has more than one plausible end point. Notebook `10` puts DAPM back under a conformal guarantee.

### Results on Hisar-3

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

## 12. Conformal prediction on DAPM

Notebook: [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)

### What this notebook does

It applies the five conformal methods of notebook `01` (split CP, class-conditional CP, RAPS, clustered CP and RC3P) to the **DAPM classifier's** probabilities instead of the baseline softmax. It uses the same calibration and evaluation pixels and $\alpha = 0.05$.

### Which probabilities are used

For the conformal step DAPM is run **deterministically**:

$$
p(x) = g\big(\mu(f(x))\big),
$$

i.e. the classifier applied to the encoder's mean code, with no latent sampling and no diffusion. Conformal prediction needs one fixed score per pixel and class. The guarantee holds for any fixed predictor, so it carries over unchanged.

For clustered CP, the class prototypes are computed in DAPM's 64-d latent space ($\mu$) instead of in the backbone's penultimate layer.

### Why do this

DAPM's classifier was trained alongside the domain-adversarial encoder of `08`. Its probabilities can therefore be calibrated differently from the baseline's, especially toward unlabelled land cover. Wrapping it in conformal prediction answers a practical question: *at the same 95% guarantee, does the DAPM classifier give smaller sets than the plain backbone?*

*How to compare.* Read split CP in the table below against split CP in the table under notebook `01`. With equal coverage, the smaller average set wins. For AlexNet the DAPM sets are much smaller (1.45 classes against 2.04). For GFNet and ViT they are about the same.

The maths of each method is given under notebook `01`, and the worked examples there apply unchanged.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 11.** Conformal prediction on DAPM probabilities: coverage / average set size (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.954 / 1.45 | 0.950 / 1.18 | 0.951 / 1.17 |
| RAPS | 0.954 / 1.50 | 0.951 / 1.19 | 0.951 / 1.17 |
| Class-conditional CP | 0.951 / 1.69 | 0.952 / 1.58 | 0.947 / 1.93 |
| Clustered CP | 0.955 / 1.50 | 0.955 / 1.53 | 0.949 / 1.98 |
| RC3P | 0.952 / 1.69 | 0.953 / 1.59 | 0.948 / 1.94 |

## 13. Spatial Multi-CP (SCMCP)

Notebook: [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

### What this notebook does

**Spatial Multi-CP (SCMCP)** combines the two ideas that came before: the 7-head Bonferroni sets of `07` and the neighbourhood smoothing of `02`. Here the smoothing is applied to each head's **probabilities**, not to conformal scores. The scores and the 7-head joint set are then computed from the smoothed probabilities. Windows of 3×3, 5×5, 7×7 and 9×9 are compared, with both RAPS and SAPS.

### The maths

For each head $h$ and each pixel $(i, j)$:

$$
\tilde p^{(h)}(i,j) = \frac{(1-\lambda)\,p^{(h)}(i,j) + \lambda\,\overline{p}^{(h)}_{N_w}(i,j)}{\big\Vert(1-\lambda)\,p^{(h)}(i,j) + \lambda\,\overline{p}^{(h)}_{N_w}(i,j)\big\Vert_1}, \qquad \lambda = 0.5,
$$

where $\overline{p}^{(h)}_{N_w}$ is the mean probability vector of the pixel's neighbours in the $w \times w$ window. Only neighbours that belong to the same set of pixels count: held-out pixels are smoothed with held-out pixels, and the scene map with the scene. Dividing by the sum makes each vector sum to 1 again.

The smoothed probabilities then go through notebook `07` unchanged: RAPS or SAPS scores, one threshold per head at level $\alpha/7$, and the intersection over the 7 heads. The Bonferroni argument still gives coverage of at least 95%.

### Worked example

Take $w = 3$, a pixel with 8 neighbours present, and one head:

* the pixel's own probabilities for (Class 4, Class 2, others): $(0.55, 0.40, 0.05)$;
* the neighbours' mean: $(0.85, 0.10, 0.05)$.

Then $\tilde p = 0.5 \times (0.55, 0.40, 0.05) + 0.5 \times (0.85, 0.10, 0.05) = (0.70, 0.25, 0.05)$. It already sums to 1, so the renormalisation changes nothing. Class 4's lead grows from 0.15 to 0.45, so this head's set is more likely to hold Class 4 alone. If the other six heads behave the same way, the joint set shrinks.

### SACP versus SCMCP

| | SACP (`02`) | SCMCP (`11`) |
|---|---|---|
| Model | single-head baseline | 7-head model from `06` |
| What is smoothed | APS conformal scores | softmax probabilities, then renormalised |
| Threshold | one, at $\alpha$ | one per head, at $\alpha/7$ |
| Final set | one set | intersection of 7 sets |

Smoothing in probability space keeps a valid probability vector for each head. The scores are computed afterwards, exactly as without smoothing.

The uncertain-pixel share is computed with the same 90th-percentile rule as in `07`, so the tie effect described there applies here as well.

### Results on Hisar-3

<p class="table-caption" markdown="span">**Table 12.** Spatial Multi-CP on held-out pixels: coverage / average set size / uncertain scene pixels, per window size.</p>

| Backbone | Score | 3×3 | 5×5 | 7×7 | 9×9 |
|---|---|---|---|---|---|
| AlexNet | RAPS | 0.985 / 4.78 / 66% | 0.985 / 4.76 / 68% | 0.985 / 4.75 / 69% | 0.985 / 4.75 / 70% |
| AlexNet | SAPS | 0.987 / 4.81 / 24% | 0.987 / 4.75 / 22% | 0.987 / 4.70 / 20% | 0.987 / 4.64 / 19% |
| GFNet | RAPS | 0.984 / 3.12 / 16% | 0.983 / 3.09 / 17% | 0.983 / 3.07 / 18% | 0.983 / 3.06 / 18% |
| GFNet | SAPS | 0.990 / 3.83 / 29% | 0.989 / 3.76 / 29% | 0.988 / 3.71 / 29% | 0.988 / 3.65 / 28% |
| ViT | RAPS | 0.985 / 3.56 / 40% | 0.984 / 3.50 / 39% | 0.983 / 3.46 / 40% | 0.983 / 3.45 / 41% |
| ViT | SAPS | 0.990 / 4.02 / 27% | 0.988 / 3.93 / 26% | 0.985 / 3.81 / 25% | 0.984 / 3.73 / 24% |

## Files

* Trained models, Excel reports and Kaggle logs: [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/tree/main/examples/hisar_3mts_uncertainty_quantification/results) (same folder layout as here)
* Result tables: [`results/tables`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/tables) · figures as saved by the run: [`results/figures`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/figures) · checksums: [`MANIFEST.json`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/MANIFEST.json)
* The notebooks exactly as they ran on Kaggle, with every cell output:

    * [`00_baseline_training.ipynb`](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb) (161 MB, on Hugging Face only: larger than GitHub's 100 MB file limit)
    * [`01_conformal_prediction.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/01_conformal_prediction.ipynb)
    * [`02_sacp_spatial_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/02_sacp_spatial_conformal.ipynb)
    * [`03_deep_ensemble_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/03_deep_ensemble_training.ipynb)
    * [`04_credit_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/04_credit_training.ipynb)
    * [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)
    * [`06_multihead_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/06_multihead_training.ipynb)
    * [`07_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/07_multi_cp.ipynb)
    * [`08_dapm_training.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/08_dapm_training.ipynb)
    * [`09_dapm_uncertainty.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/09_dapm_uncertainty.ipynb)
    * [`10_dapm_conformal.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/10_dapm_conformal.ipynb)
    * [`11_spatial_multi_cp.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/11_spatial_multi_cp.ipynb)

The figures on this page are generated by `tools/release/make_figures.py` from these files: maps are read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from the result tables.
