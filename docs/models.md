# How the results are produced: models and pipeline

The result pages show *what* each method found. This page shows *how*: which data go in, which networks are
trained, and how each network's output turns into a table or a map. All settings below are read from the
Hisar-3 notebooks (the examples use the same code with their own band counts and class counts).

## 1. The pipeline at a glance

```mermaid
flowchart LR
    A["Scene<br/>H × W × B bands<br/>+ reference labels"] --> B["9 × 9 patch<br/>around every<br/>labelled pixel"]
    B --> C{"Spatial block split"}
    C -->|train 176,021| D["00 · Train 3 backbones<br/>AlexNet · GFNet · ViT-UNet"]
    C -->|val 42,833| D
    C -->|cal 62,188| E["Calibration scores"]
    C -->|eval 62,188| F["Evaluation"]
    D --> G["01 · Conformal sets<br/>split · class-cond. · RAPS<br/>clustered · RC3P"]
    D --> H["02 · SACP<br/>spatially smoothed scores"]
    D --> I["03 · Deep ensembles<br/>5 seeds × 3 backbones"]
    I --> J["04 · CREDIT student"]
    I --> K["05 · CreDE credal sets"]
    D --> L["06 · Multi-head models<br/>7 heads"]
    L --> M["07 · Multi-CP"]
    L --> N["11 · Spatial Multi-CP"]
    D --> O["08 · DAPM<br/>VAE + diffusion"]
    O --> P["09 · DAPM sampling"]
    O --> Q["10 · DAPM + conformal"]
    E --> G & H & M & N & Q
    F --> G & H & J & K & M & N & P & Q
```

**Why patches.** Each pixel is classified from the 9 × 9 neighbourhood around it, so the network sees the
spectral signature of the pixel *and* its spatial context. On Hisar-3 a patch is 9 × 9 × 4 (four bands).

**Why a spatial block split.** Neighbouring pixels are almost identical. If a test pixel's neighbours were in the
training set, accuracy would be inflated. The scene is therefore split into blocks, and training pixels whose
9 × 9 patch would touch a calibration or evaluation pixel are removed. The calibration set is used only to set
conformal thresholds; the evaluation set is used only to report results.

## 2. The three backbones (notebook 00)

All three take a 9 × 9 × B patch and output a softmax over the classes (8 on Hisar-3). Their penultimate layer is
also used later as a *feature vector* (by DAPM and by clustered conformal prediction).

### AlexNet-style CNN

```mermaid
flowchart LR
    I["9×9×4 patch"] --> C1["Conv 3×3, 96"] --> C2["Conv 3×3, 256"] --> C3["Conv 3×3, 384"]
    C3 --> C4["Conv 3×3, 384"] --> C5["Conv 3×3, 256"] --> P["MaxPool 2×2<br/>→ 5×5×256"]
    P --> F["Flatten<br/>6,400"] --> D1["Dense 4096<br/>+ dropout"] --> D2["Dense 1024<br/>+ dropout"]
    D2 --> D3["Dense 256<br/>+ dropout"] --> D4["Dense 32<br/>(features)"] --> S["Softmax<br/>8 classes"]
```

Five 3 × 3 convolutions (ReLU, "same" padding, so the 9 × 9 size is kept), one max-pool, four dense layers
(dropout 0.25). Trained with Adagrad and a cosine learning-rate schedule between 0.02 and 0.005, for 100 epochs,
batch 128; the checkpoint with the best validation accuracy is kept. **Feature vector: 32 values.**

### GFNet (global filter network)

```mermaid
flowchart LR
    I["9×9×4 patch"] --> T["Cut into 3×3 tokens<br/>9 tokens × 36 values"]
    T --> E["Linear projection 512<br/>+ position embedding"]
    E --> B["5 × GF block"]
    B --> N["LayerNorm"] --> G["Global average<br/>over tokens"] --> S["Softmax"]
    subgraph GF["GF block (repeated 5 times)"]
      direction LR
      a["LayerNorm"] --> b["2-D FFT over<br/>the 3×3 token grid"] --> c["× learnable<br/>complex filter"] --> d["inverse FFT"]
      d --> e["LayerNorm"] --> f["MLP 2048 → 512<br/>GELU"] --> g["+ residual"]
    end
```

Instead of attention, each block mixes the tokens with a **learnable filter in the frequency domain**: the token
grid is Fourier-transformed, multiplied element-wise by a complex weight, and transformed back. This is a global
mixing at the cost of an FFT. **Feature vector: 512 values.**

### ViT-UNet

```mermaid
flowchart LR
    I["9×9×4 patch"] --> T["9 tokens of 3×3"] --> E["Projection 256<br/>+ [CLS] token<br/>+ position embedding"]
    E --> L1["Blocks 1–7<br/>(stored)"] --> L2["Blocks 8–12"]
    L1 -. "U-Net skips: blocks 8–12 add<br/>the outputs of blocks 5, 4, 3, 2, 1" .-> L2
    L2 --> C["LayerNorm → [CLS] vector"] --> H["Head 512 → 256 → 128 → 64<br/>GELU + dropout"] --> S["Softmax"]
```

Twelve transformer blocks (4 attention heads, MLP 512). The outputs of the first half are **added back** into the
mirror-image blocks of the second half, like the skip connections of a U-Net, which keeps low-level detail. The
[CLS] token is classified by a four-layer head. **Feature vector: 64 values.**

GFNet and ViT-UNet are trained with AdamW (learning rate 3·10⁻⁴, weight decay 10⁻⁴, cosine decay, gradient
clipping 1.0) and cross-entropy with label smoothing 0.05; the checkpoint with the lowest validation loss is kept.
If a GPU runs out of memory, a smaller fallback configuration is used and recorded in the results table.

## 3. From a trained model to a prediction set (notebooks 01, 02)

```mermaid
flowchart LR
    M["Trained backbone"] --> P1["Softmax on<br/>calibration pixels"] --> S1["Score per pixel<br/>e.g. 1 − p(true class)"]
    S1 --> Q["Threshold q̂ =<br/>⌈(n+1)(1−α)⌉-th score"]
    M --> P2["Softmax on<br/>evaluation pixel"] --> SET["Set = every class<br/>with score ≤ q̂"]
    Q --> SET
    SET --> R["Coverage, set size,<br/>uncertain-pixel map"]
```

No network is retrained: conformal prediction only uses the softmax outputs. SACP (02) adds one step between the
score and the threshold — each pixel's score is averaged with its neighbours' scores in a 3 × 3 … 9 × 9 window.

## 4. Deep ensembles, CREDIT and CreDE (notebooks 03–05)

```mermaid
flowchart LR
    subgraph ENS["03 · Deep ensemble (per backbone)"]
      direction TB
      m1["member seed 43"] & m2["seed 44"] & m3["seed 45"] & m4["seed 46"] & m5["seed 47"]
    end
    ENS --> MEAN["Mean probability<br/>→ TU = AU + EU"]
    ENS --> BOUNDS["Min / max per class<br/>→ credal interval"]
    BOUNDS --> CREDE["05 · CreDE<br/>interval dominance<br/>→ credal set"]
    MEAN --> T["04 · CREDIT targets"]
    BOUNDS --> T
    T --> ST["Student = backbone + 4 heads<br/>p* · p_low · Δp · AU"]
```

* **Ensemble members** are the same architecture trained five times from different random seeds (25 epochs,
  AdamW, label smoothing 0.05). Their disagreement is the *epistemic* part of the uncertainty.
* **CREDIT student.** One network distils the ensemble. It is the backbone with its softmax removed and four new
  heads on the feature vector:

```mermaid
flowchart LR
    I["9×9×B patch"] --> BB["Backbone<br/>(up to the feature layer)"]
    BB --> H1["p*: softmax<br/>ensemble mean"]
    BB --> H2["p_low: sigmoid<br/>lower bounds"]
    BB --> H3["Δp: sigmoid<br/>interval widths"]
    BB --> H4["AU: sigmoid<br/>aleatoric uncertainty"]
```

  It is trained with a KL loss on p* and squared-error losses on the other three heads, so a single forward pass
  gives what the five members give together.
* **CreDE** uses no new network: it turns the members' per-class minimum and maximum into a set of classes that
  no other class clearly beats (interval dominance).

## 5. Multi-head models (notebooks 06, 07, 11)

```mermaid
flowchart LR
    I["9×9×B patch"] --> BB["Shared backbone<br/>(AlexNet / GFNet / ViT-UNet)"]
    BB --> h1["head 1 softmax"] & h2["head 2"] & h3["head 3"] & h4["head 4"] & h5["head 5"] & h6["head 6"] & h7["head 7"]
    h1 & h2 & h3 & h4 & h5 & h6 & h7 --> CP["Conformal set per head<br/>at level α/7"]
    CP --> X["Intersection of the 7 sets<br/>(Bonferroni ⇒ ≥ 1 − α)"]
```

One backbone, seven independent softmax heads trained together. Multi-CP (07) builds a conformal set for each
head at level α/7 and keeps the classes in all seven. Spatial Multi-CP (11) first smooths each head's
probabilities over the pixel's neighbourhood.

## 6. DAPM (notebooks 08–10)

```mermaid
flowchart LR
    I["Patch"] --> F["Frozen backbone<br/>feature vector f"]
    F --> ENC["VAE encoder<br/>256 → 256 → μ, log σ² (64-d)"]
    ENC --> Z["z = μ + σ·ε"]
    Z --> DS["Decoder (source)<br/>reconstruct f"]
    Z --> DT["Decoder (target)<br/>reconstruct f"]
    Z --> CL["Classifier<br/>128 → softmax g(z)"]
    Z --> GRL["Gradient reversal<br/>→ domain discriminator"]
    CL --> DIF["Label diffusion<br/>ε_φ(z, y_t, g, t)<br/>T = 100 steps"]
    Z --> DIF
    DIF --> OUT["30 label samples<br/>→ flip rate (09)"]
    CL --> CP["g(μ) → conformal (10)"]
```

* **Stage 1 (15 epochs):** encoder, two decoders, classifier and discriminator are trained together. The losses
  are reconstruction (weight 1), KL to a standard normal (0.01), cross-entropy on labelled pixels (1) and the
  domain loss through the gradient-reversal layer (0.2). Gradient reversal pushes the encoder to make labelled
  (source) and unlabelled (target) pixels indistinguishable in the latent space.
* **Stage 2 (15 epochs):** a small network learns to remove noise from a one-hot label over 100 diffusion steps,
  guided by z and by the classifier's output. Pseudo-labels of unlabelled pixels count with weight 0.5.
* **Use:** notebook 09 draws 30 labels per pixel and flags pixels whose draws disagree; notebook 10 runs the five
  conformal methods on the deterministic classifier output g(μ).

## 7. Where each result comes from

| Result page | Network(s) used | Trained in | What is computed |
|---|---|---|---|
| 00 Baseline | AlexNet, GFNet, ViT-UNet | 00 | accuracy, κ, F1, maps |
| 01 Conformal | baseline softmax | — | 5 conformal methods: coverage, set size |
| 02 SACP | baseline softmax | — | smoothed scores, 4 window sizes |
| 03 Ensembles | 5 members × 3 backbones | 03 | ensemble accuracy, TU / AU / EU |
| 04 CREDIT | student (4 heads) | 04 | distilled bounds and uncertainty |
| 05 CreDE | ensemble members | — | credal sets |
| 06–07 Multi-CP | 7-head models | 06 | joint conformal sets |
| 08–10 DAPM | VAE + classifier + diffusion | 08 | flip rate; conformal on g(μ) |
| 11 Spatial Multi-CP | 7-head models | 06 | smoothed joint sets, 4 windows |
