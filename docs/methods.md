# Pipeline & methods

Every dataset runs the **same 12-stage pipeline**, one Jupyter notebook per stage, executed top to bottom
in one chain on Kaggle (stages read the models written by earlier stages). The notebooks of each dataset are
in `examples/<dataset>/`; the executed copies, with all outputs, are in `examples/<dataset>/results/executed_notebooks/`.

```mermaid
flowchart LR
    D[(Scene + labels)] --> S[Shared spatial<br/>block split]
    S --> B0[00 Baseline training<br/>AlexNet · GFNet · ViT-UNet]
    B0 --> B1[01 Conformal prediction<br/>Split · RAPS · Class-cond. · Clustered · RC3P]
    B0 --> B2[02 SACP<br/>spatial conformal]
    S --> E3[03 Deep ensembles<br/>5 members / backbone]
    E3 --> C4[04 CREDIT<br/>distilled credal student]
    E3 --> C5[05 CreDE<br/>credal ensemble]
    S --> M6[06 Multi-head training] --> M7[07 Multi-CP] --> M11[11 Spatial Multi-CP]
    B0 --> P8[08 DAPM training] --> P9[09 DAPM uncertainty]
    P8 --> P10[10 Conformal on DAPM]
```

| Stage | Notebook | What it does |
|---|---|---|
| 00 | `baseline/model_training.ipynb` | Trains the three backbones on 9×9 patches; checkpoint chosen on the validation split; accuracy, κ, NLL, Brier, ECE |
| 01 | `baseline/model_uncertainty_comparison.ipynb` | Split CP, RAPS, class-conditional CP, clustered CP, RC3P on the baseline probabilities |
| 02 | `sacp/model_sacp_comparison.ipynb` | SACP: conformal scores smoothed over the scene, windows 3, 5, 7, 9 |
| 03 | `ensemble/model_training_ensembles.ipynb` | Five independently initialised members per backbone |
| 04 | `credit/model_training_credit.ipynb` | CREDIT student distilled from the ensemble (four heads: p\*, p_low, Δp, AU) |
| 05 | `ensemble/model_uncertainty_credal_ensemble.ipynb` | CreDE: total / aleatoric / epistemic uncertainty and credal sets from the ensemble |
| 06 | `multi_cp/model_training_multihead.ipynb` | Multi-head versions of the backbones |
| 07 | `multi_cp/model_uncertainty_multicp.ipynb` | Multi-CP (RAPS and SAPS scores) with a joint, Bonferroni-corrected set |
| 08 | `dapm/model_training_dapm_full.ipynb` | DAPM: domain-adversarial encoder + diffusion model on frozen backbone features |
| 09 | `dapm/model_uncertainty_dapm_full.ipynb` | DAPM posterior draws → flip-rate uncertainty map |
| 10 | `dapm/Model_uncertainty_dapm_cp.ipynb` | The stage-01 conformal methods on DAPM probabilities |
| 11 | `multicp_sacp/Model_uncertainty_multicp_sacp.ipynb` | Multi-CP on spatially smoothed multi-head probabilities, windows 3–9 |

## Data split (shared by every stage and every model)

Labelled pixels are grouped into 10×10 spatial blocks. Whole blocks are assigned to **train / validation /
calibration / evaluation** (target shares 60 / 15 / 12.5 / 12.5 % of labelled pixels, rare classes placed first so
each role receives them). Training and validation pixels whose 9×9 input patch would contain a calibration or evaluation
pixel are dropped, so **no held-out label is ever seen inside a training patch**. The split is computed once from the
label map with a fixed seed, is identical in all 12 notebooks, and every notebook verifies at run time that its
pixel order matches it.

!!! info "The full mathematics"
    This page gives the formulas in short. The derivations, proofs, worked examples and limits of every method are in
    [The mathematics of the study](theory/index.md).

## Conformal prediction

With calibration scores $s_1,\dots,s_n$ and miscoverage $\alpha$ (here $\alpha = 0.05$), the threshold is the
finite-sample quantile

$$\hat q = s_{(k)},\qquad k = \lceil (n+1)(1-\alpha) \rceil ,\qquad \hat q = +\infty \text{ if } k > n,$$

and the prediction set of a test pixel $x$ is $C(x) = \{\,y : s(x, y) \le \hat q\,\}$. If calibration and
evaluation pixels are exchangeable, $P\big(Y \in C(X)\big) \ge 1-\alpha$.

| Method | Score / rule |
|---|---|
| Split CP | $s(x,y) = 1 - \hat p_y(x)$ |
| RAPS | $s = \sum_{j \text{ ranked above } y} \hat p_j + u\,\hat p_y + \lambda\,(\mathrm{rank}_y - k_{reg})^+$, $u \sim U(0,1)$ |
| Class-conditional CP | one $\hat q_c$ per class, calibrated on that class only |
| Clustered CP | classes clustered on embeddings (half the calibration set), one $\hat q$ per cluster (other half) |
| RC3P | class-wise thresholds plus a rank limit, chosen on calibration data |
| SACP | APS scores smoothed on the scene: $\tilde s = (1-\lambda)\,s + \lambda\,\overline{s}_{\text{neighbours}}$ |
| Multi-CP | each of $K$ heads at level $\alpha/K$; the set is the **intersection** of the head sets (valid joint guarantee) |

Coverage and set size are always measured on the **evaluation** pixels, which are never used for training,
checkpointing or calibration.

## Ensembles and credal methods

For an ensemble of $M$ members with class probabilities $p_m$ and $C$ classes (all values divided by $\ln C$ so
they lie in $[0, 1]$):

$$\mathrm{TU} = H\!\Big(\tfrac1M\textstyle\sum_m p_m\Big),\qquad
\mathrm{AU} = \tfrac1M\textstyle\sum_m H(p_m),\qquad
\mathrm{EU} = \mathrm{TU} - \mathrm{AU}\ \ (\text{mutual information}).$$

**CreDE** uses the member-wise minimum and maximum as credal bounds. **CREDIT** distils the ensemble into one
student network with four heads ($p^\*$, $p_{low}$, $\Delta p$, AU); its bounds are $[p_{low},\, p_{low}+\Delta p]$.
Credal *sets* keep class $k$ unless another class is certainly better: $k \in C(x) \iff \overline{p}_k \ge \max_j \underline{p}_j$.
These sets have **no coverage guarantee**.

## DAPM

A domain-adversarial encoder and a diffusion model are trained on frozen backbone features. For each pixel,
30 reverse-diffusion draws give 30 class-probability vectors; the **flip rate** is the fraction of draws whose
predicted class differs from the class of the mean probability. A pixel is flagged uncertain when the flip rate
exceeds 0.05.

## Backbones

| Backbone | Idea |
|---|---|
| AlexNet-style CNN | convolutional baseline on 9×9×B patches |
| GFNet | global filter network: learnable filters in the 2-D Fourier domain of the token grid |
| ViT-UNet | vision transformer encoder with a U-Net-style decoder |
