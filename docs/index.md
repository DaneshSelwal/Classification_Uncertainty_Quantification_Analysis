# Classification Uncertainty Quantification for Remote Sensing

**How far can a land-cover map be trusted, pixel by pixel?** This project trains three deep classifiers
(AlexNet-style CNN, GFNet, ViT-UNet) on hyperspectral, multispectral and SAR scenes and attaches a calibrated
measure of uncertainty to every pixel with nine families of methods: split, adaptive (RAPS), class-conditional,
clustered and rank-calibrated (RC3P) conformal prediction, spatially-aware conformal prediction (SACP),
multi-head conformal prediction (Multi-CP), credal deep ensembles (CreDE, CREDIT) and a diffusion model (DAPM).

<div class="grid cards" markdown>

- **Main study — [Hisar-3](datasets/hisar-3.md)**
  1733×2647 scene, 497,400 labelled pixels, 62,188 held-out evaluation pixels.
  Replicated end-to-end through an independent data pipeline: [Planet Hisar](datasets/planet-hisar.md).

- **[Pipeline & methods](methods.md)**
  12 notebooks, one shared leakage-free spatial split, the formulas behind every method.

- **[Results across datasets](benchmark.md)**
  11 datasets, 132 executed notebooks, every number read from the run outputs.

- **[Reproducibility](reproducibility.md)**
  Kaggle runs, SHA-256 manifests, trained models on Hugging Face.

</div>

## What makes the results trustworthy

* **No spatial leakage.** Whole 10×10 blocks are assigned to train / validation / calibration / evaluation, and
  training patches that would contain a held-out pixel are dropped. Accuracy and coverage are measured on pixels
  the models never saw, not even inside a neighbouring patch.
* **One split for everything.** All 12 stages and all three backbones use the same split; each notebook stops if
  its pixel order does not match it.
* **Corrected methods.** The v1 code was audited; 32 issues (20 in the methods, 12 runtime) were fixed and documented
  ([v2.0 corrections](fixes.md)), e.g. finite-sample conformal quantiles, the Bonferroni joint set for Multi-CP,
  a proper total / aleatoric / epistemic decomposition and a GFNet FFT over the correct axes.
* **Untouched outputs.** The notebooks are published exactly as they ran on Kaggle, with all cell outputs, and
  every result file is listed with its SHA-256 hash.

## Where things are

| What | Where |
|---|---|
| Code (notebooks), executed notebooks, tables, figures | [GitHub](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis) — `examples/<dataset>/` |
| Trained models (`.keras`), Excel reports, large tables, Kaggle logs | [Hugging Face](https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification) — `<dataset>/` |
| Input data | public Kaggle datasets, linked on each dataset page |
