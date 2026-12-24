# 00 · Baseline training

*Hisar-3, main study*


Notebook: [`00_baseline_training.ipynb`](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/00_baseline_training.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Softmax and calibration](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/calibration/) · [Metrics](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/metrics/).*

## What this notebook does

It trains the three backbone classifiers that every later notebook builds on: an AlexNet-style CNN, a Global Filter Network (GFNet) and a Vision Transformer with U-Net-style skip connections (ViT). Each model receives a small image patch centred on a pixel and returns a probability for each of the 8 classes.

## Input: from a scene to patches

The scene is a 1733 × 2647 × 4 array. Each band $b$ is stretched to $[0,1]$ with its own 2nd and 98th percentiles:

$$
\tilde x_b = \frac{\operatorname{clip}(x_b,\;P_2(x_b),\;P_{98}(x_b)) - P_2(x_b)}{P_{98}(x_b) - P_2(x_b)} .
$$

A pixel's input is the $9 \times 9 \times 4$ patch around it, with edge padding at the scene border. The patch lets the model see the pixel's neighbourhood: a field edge, a road, or texture.

*Example.* Suppose band 1 has $P_2 = 210$ and $P_{98} = 1410$. A raw value of 810 becomes $(810-210)/1200 = 0.50$. A value of 1600 is first clipped to 1410 and becomes 1.0.

## The spatial split

Neighbouring pixels in a remote-sensing scene are almost copies of each other. With a random pixel split, a test pixel's neighbour is usually in the training set, so accuracy looks better than it is. Every notebook therefore uses the same **spatial block split**:

1. The labelled pixels are grouped into $10 \times 10$-pixel blocks.
2. Whole blocks are assigned to training (60%), validation (15%), calibration (12.5%) or evaluation (12.5%). Blocks are processed from rarest class content to commonest, so each role receives some pixels of every class.
3. A training or validation pixel is dropped if its $9 \times 9$ patch would contain a calibration or evaluation pixel. No information leaks from the held-out pixels into training.

For Hisar-3 this gives 176,021 training, 42,833 validation, 62,188 calibration and 62,188 evaluation pixels. The rest of the 497,400 labelled pixels are dropped by the guard in step 3. "Test" below means calibration plus evaluation, 124,376 pixels.

## The three backbones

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

## Training and the metrics reported

The models are trained for 100 epochs with cross-entropy, $\mathcal L = -\log p_{y}(x)$; GFNet and ViT use it with label smoothing 0.05, AlexNet without. The best checkpoint on the validation split is kept (validation accuracy for AlexNet, validation loss for GFNet and ViT). Five metrics are then computed on the 124,376 test pixels:

* **Accuracy** and **Cohen's κ**. κ corrects accuracy for agreement expected by chance: $\kappa = (p_o - p_e)/(1-p_e)$, where $p_o$ is the observed accuracy and $p_e = \sum_k p_k^{\text{true}}\, p_k^{\text{pred}}$.
* **Macro F1**: the F1 score of each class, averaged without weighting by class size. Small classes therefore count as much as large ones.
* **Negative log-likelihood**: $\text{NLL} = -\frac1n\sum_i \log p_{y_i}(x_i)$. It heavily penalises confident mistakes.
* **Brier score**: $\frac1n\sum_i\sum_k (p_k(x_i) - \mathbb 1[y_i=k])^2$, the squared distance between the probability vector and the one-hot truth.
* **Expected calibration error (ECE)** with 15 equal-width confidence bins $B_m$: $\text{ECE} = \sum_m \frac{|B_m|}{n}\,\big|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\big|$.

*Worked example (ECE).* Suppose 1,000 pixels fall in the confidence bin $[0.80, 0.87)$, their mean confidence is 0.83 and 760 of them are correct. Their gap is $|0.76 - 0.83| = 0.07$. If they are 10% of all test pixels, they add $0.10 \times 0.07 = 0.007$ to the ECE. A model with ECE 0.035, as ViT has here, is on average 3.5 percentage points away from its stated confidence.

## Results on Hisar-3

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

