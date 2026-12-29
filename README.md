# Classification Uncertainty Quantification for Remote Sensing

[![Website](https://img.shields.io/badge/website-results-teal)](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-Hugging%20Face-yellow)](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification)
[![Checks](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/actions/workflows/checks.yml/badge.svg)](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/actions/workflows/checks.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Pixel-wise land-cover classification of hyperspectral, multispectral and SAR imagery **with a calibrated
uncertainty for every pixel**. Three backbones (AlexNet-style CNN, GFNet, ViT-UNet) are combined with nine
families of uncertainty methods and evaluated on 10 datasets under one leakage-free spatial split:

| Family | Methods |
|---|---|
| Conformal prediction | Split CP, RAPS, class-conditional CP, clustered CP, RC3P |
| Spatial conformal prediction | SACP, spatial Multi-CP |
| Multi-head conformal prediction | Multi-CP (RAPS / SAPS scores, Bonferroni joint set) |
| Credal / ensemble | CreDE (credal deep ensemble), CREDIT (distilled credal student) |
| Generative | DAPM (domain-adversarial diffusion, flip-rate uncertainty) |

**→ Results, figures and the full method description: [project website](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/)**

**→ How each method works, with derivations, proofs and worked examples: [the mathematics](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/)**

## Main study: Hisar-3

The main result is the **Hisar-3** scene (1733×2647 pixels, 4 bands, 8 classes, 497,400 labelled pixels): it has the
largest held-out evaluation set (62,188 pixels, every class ≥ 901 pixels), so its coverage estimates are the most
precise; 14 of its 15 conformal method–backbone combinations reach the 0.95 coverage target.

On the example datasets the target is often missed (from 0 of 15 combinations on Pavia University to 12 of 15 on
ETM 108). The spatial split puts calibration and evaluation pixels in different blocks of the scene, which weakens
the exchangeability that the conformal guarantee assumes; small evaluation sets add noise. Each dataset page reports
where coverage falls short and for which classes. Each result comes from a single training run; see
[run-to-run variation](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/reproducibility/#run-to-run-variation).
See [`examples/hisar_3mts_uncertainty_quantification/`](examples/hisar_3mts_uncertainty_quantification/).

## Repository layout

```text
examples/<dataset>/                  one folder per dataset (10)
├── baseline/ sacp/ ensemble/ credit/ multi_cp/ dapm/ multicp_sacp/
│                                    the 12 pipeline notebooks (stage 00–11)
├── results/
│   ├── executed_notebooks/          the notebooks exactly as they ran on Kaggle, with all outputs
│   ├── tables/                      every CSV / JSON result table of the run
│   ├── figures/                     figures saved by the run + images extracted from notebooks and reports
│   ├── run_status.json              stage-by-stage status and run time
│   └── MANIFEST.json                SHA-256 of every result file (GitHub and Hugging Face)
└── README.md                        dataset card with the key numbers (generated from the tables)
docs/                                website source (GitHub Pages)
provenance/                          every Kaggle run: registry, final run plan, smoke runs
tools/                               notebook checks, Kaggle runner, release scripts
```

Model weights (`.keras`), Excel reports, large per-pixel tables and the Kaggle logs are on
**[Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification)**, with the same layout:
`examples/<dataset>/results/` (models in `results/models/`).

## Datasets

| Dataset | Type | Scene | Bands | Classes | Role |
|---|---|---|---|---|---|
| [Hisar-3](examples/hisar_3mts_uncertainty_quantification/) | multispectral | 1733×2647 | 4 | 8 | **main study** |
| [Indian Pines](examples/indian_pines_uncertainty_quantification/) | hyperspectral (AVIRIS) | 145×145 | 220 | 16 | example |
| [Pavia University](examples/pavia_university_uncertainty_quantification/) | hyperspectral (ROSIS) | 610×340 | 103 | 9 | example |
| [Pavia Centre](examples/pavia_uncertainty_quantification/) | hyperspectral (ROSIS) | 1096×715 | 102 | 9 | example |
| [DIAS](examples/dias_uncertainty_quantification/) | hyperspectral | 512×512 | 65 | 8 | example |
| [6-Band](examples/6_band_uncertainty_quantification/) | multispectral | 330×307 | 6 | 7 | example |
| [ETM 108](examples/multispectral_uncertainty_quantification/) | multispectral stack | 330×307 | 108 | 7 | example |
| [372-Band](examples/372_band_uncertainty_quantification/) | hyperspectral | 1101×566 | 372 | 13 | example |
| [Achla SAR](examples/achla_multi_temporal_uncertainty_quantification/) | multi-temporal SAR | 964×1028 | 32 | 12 | example |
| [Hissar-25](examples/hissar_25_uncertainty_quantification/) | multispectral | 722×1014 | 4 | 8 | example |

## Quick start

```bash
git clone https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis.git
cd Classification_Uncertainty_Quantification_Analysis
pip install -r requirements.txt

# trained models of one dataset (no training needed)
hf download DaneshSelwal/Classification-Uncertainty-Quantification \
    --include "examples/indian_pines_uncertainty_quantification/results/models/*" --local-dir hf

# static checks of all 132 pipeline notebooks (seconds, no GPU)
python tools/check_notebooks.py
```

The notebooks were run on Kaggle (Python 3.13, TensorFlow 2.21, Keras 3.13); how, and how to rerun them, is
described in [Reproducibility](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/reproducibility/).

## Version 2.0

This release contains only the corrected **v2.0** pipeline. The v1 code was audited and 32 issues were fixed
(spatial leakage, checkpoint selection on test data, conformal quantiles, the Multi-CP joint set, the uncertainty
decomposition, the GFNet FFT axes, …); see [v2.0 corrections](docs/fixes.md). The earlier state of the repository
is kept under the git tag [`v1-archive`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/tree/v1-archive).

The notebooks repeat their helper code (each stage is self-contained so it can run alone on Kaggle). To use the methods
in your own code, install the tested Python package [`clauq`](https://github.com/DaneshSelwal/clauq) (`pip install clauq`).

## Citation

See [`CITATION.cff`](CITATION.cff).

## Authors

* **Danesh Selwal**: principal author. Study design, datasets, the notebook pipeline and the experiments.
* **Dr. Mahesh Pal**: co-author and supervisor; provided the remote-sensing scenes other than Indian Pines and Pavia.
* **Claude (Anthropic)**, AI assistant (Claude Opus 5.5 in Claude Code): co-author of the v2.0 release, under
  the principal author's direction. Notebook review and corrections, merging the Kaggle outputs, release tooling,
  the method explanations and this documentation. Details: [Authors](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/authors/).

## References

The methods, models, datasets and software this work builds on, with notes where a notebook adapts a method:
[References](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/references/)
([source](docs/references.md)).

## License

[Apache-2.0](LICENSE). The input datasets keep their own licences (see each dataset page).
