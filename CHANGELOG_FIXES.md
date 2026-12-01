# version2.0: fixes applied to the 12 pipeline notebooks of every dataset suite

All fixes were reviewed on Indian Pines and approved by the project owner on 2026-11-22. They are
generic: no value is tuned for one dataset. Each changed code line is marked `# FIX <ID>` in the
notebooks.

| ID | Notebook(s) | Problem in v1 | Fix in v2.0 |
|----|-------------|---------------|-------------|
| C1 | all | Each notebook / model drew its own random split; AlexNet used a different "legacy" split, so it was calibrated on its own training pixels (~77 % overlap). | One shared split (`make_shared_split`) built from the label map, identical in every notebook and for every model. A runtime check (`check_split_alignment`) stops the run if a notebook's patch order does not match the split. |
| C2 | ensemble training | Member 1 of the ensemble overwrote the baseline `{model}_best/_final.keras`, so later notebooks silently used an ensemble member as "baseline". | Baseline files are never overwritten; visualisation reads the ensemble member directly. |
| C3 | baseline / ensemble / CREDIT / multi-head training | Checkpoints were selected on the **test** split. | Checkpoint selection and early stopping use the validation split only. |
| C4 | all | Random pixel split: 100 % of evaluation pixels had training pixels inside their 9x9 patch (spatial leakage). DAPM metrics were computed on all labelled pixels (mostly training). | Spatial block split: 10x10 blocks assigned train / val / cal / eval (stratified, rare classes first), and train/val pixels within `patch_size // 2` of a held-out pixel are dropped (0 % leakage). DAPM metrics on held-out pixels only. |
| C5 | every GFNet | `tf.signal.fft2d` / `rfft2d` act on the two innermost axes, i.e. (token, channel) instead of the spatial token grid. | Channels moved first, FFT over the token grid, filter weights shaped per channel, transpose back. |
| H6 | split CP family | Quantile level capped at 1, so for small calibration sets q_hat was the max score instead of +inf (coverage not guaranteed). | `conformal_qhat`: the ceil((n+1)(1-alpha))-th smallest score, +inf when that rank exceeds n. |
| H7 | RAPS | Degenerate (set size always 1). | Randomised RAPS score `above + u * p_y + lambda * max(rank + 1 - k_reg, 0)` with the same u for all candidate labels. |
| H8 | RC3P | Rank-selection criterion computed on the evaluation set. | Computed on calibration data. |
| H9 | baseline CP | Spatial (SACP) code was dead / never called and wrong. | Replaced by the shared correct implementation. |
| H10 | SACP, spatial Multi-CP | Smoothing formula wrong (`(1-lambda) * ori + neigh`); calibration and map used different procedures (cal / eval smoothed in separate sparse volumes). | `(1-lambda) * p + lambda * mean(neighbours)`; the full scene is smoothed once and calibration, evaluation and the map read from that one map. Vectorised (identical numbers to the loop, max diff 1e-16). |
| H11 | Multi-CP, spatial Multi-CP | No Bonferroni correction for the intersection of K heads; no finite-sample (n+1) correction; set size was the per-head average, not the joint set; misaligned coverage indices. | Each head at alpha/K with `conformal_qhat`; joint (intersection) set used for both coverage and size. |
| H12 | Multi-CP maps | Class id 7 hard-coded as "unlabelled" and painted uncertain; full-image coverage computed on all pixels. | No hard-coded class; coverage on evaluation pixels only (others get label -1 and are ignored). |
| H13 | CREDIT | AlexNet split silently overridden (20 % train, seed 42). | Override removed; shared split. |
| H14 | CREDIT, CreDE | Normalised `p_min` used as a lower bound (it is not); TU = AU + EU added an entropy (nats) to a probability width. | CreDE: TU = H(mean)/ln C, AU = mean member entropy / ln C, EU = TU - AU (mutual information). CREDIT student has four heads (p_star, p_low, delta_p, au) trained on the same ensemble quantities; bounds = [p_low, p_low + delta_p]. All three values lie in [0, 1] and AU + EU = TU. |
| H15 | DAPM | Welch independent-samples t-test on paired, dependent diffusion draws (drifts to "certain" as samples grow). | Flip rate: fraction of draws whose argmax differs from the mean-probability argmax; uncertain when > threshold. |
| M16 | baseline training | Reported metrics came from the final-epoch model, but later notebooks load the best checkpoint. | Metrics computed after reloading the best checkpoint. |
| M18 | ensemble training | A reused (skipped) member wrote a dummy history of zeros. | NaN history and NaN training time. |
| M19 | ClCP | Same calibration data used to fit the class clusters and to compute the quantiles. | Half of calibration fits the clusters, the other half calibrates. |
| M20 | Multi-CP | External repo `yamtawa/Multi-CP` cloned at an unpinned HEAD. | Pinned to commit `fc252502d0bd2e2311f872672e3b70f7f64bcb74`. |
| K1 | Excel writers | `xlsxwriter` crashed on inf (now valid for q_hat). | `nan_inf_to_errors` option. |
| K2 | all with confusion matrices / reports | With the spatial split a very small class can have no held-out pixel; `confusion_matrix` / `classification_report` then returned fewer rows than class names and the plot crashed. | `labels=np.arange(num_classes)` everywhere, so every class keeps its row (empty classes show zeros). |
| K3 | spatial Multi-CP | Final table check hard-coded 4 SACP window sizes (24 rows). | Row count derived from `SACP_WINDOW_SIZES`. |
| K4 | DIAS, 6-Band (all) | Unguarded `from google.colab import drive` / `drive.mount` crashed outside Colab. | Import in `try/except ImportError`; mount only in Colab. The Kaggle runner maps `/content/drive/My Drive/Classification` to `/kaggle/working`. |
| K5 | DIAS (9 notebooks), 6-Band DAPM (2) | DIAS stages read models from separate v1 Kaggle datasets under coded names whose meaning differs between notebooks (k005 = AlexNet in SACP, ViT in DAPM), so a chained run could not use its own models; 6-Band DAPM training saved to `dapm/dapm_full_artifacts` but the consumers read `dapm/models/dapm_full_artifacts`. | A cell after the path set-up selects the models / artefacts written by the earlier stages of the same run (original file names under `/kaggle/working`); the old lookup stays as fallback. |
| C1b | DIAS, 6-Band multi-head training | Shared split was called with `y_img`, which these notebooks do not define (their label image is `y`). | `make_shared_split(y, ...)`. |
| K6 | 6-Band (stages 1, 2, 9, 10, 11) | `pip install xlsxwriter openpyxl` was indented inside `if 'google.colab' in sys.modules:`, causing `ModuleNotFoundError: No module named 'xlsxwriter'` on Kaggle's Python 3.13 image. | Unconditional `import` check + `pip install -q xlsxwriter openpyxl` outside the Colab guard (also pre-installed by `make_suite_kernel.py`). |
| K7 | Pavia Centre DAPM (stages 8, 10) | On Pavia Centre (`148,152` labelled `9x9x102` patches = `4.9 GB` `X_all`), keeping `X_all`/`X_target_all` plus uncollected `tf.data.Dataset` shuffle buffers and per-batch `@tf.custom_gradient` closures in `GradientReversal.call` exceeded Kaggle's 29 GB container RAM (`DeadKernelError` in Stage 2). | Free `X_all`/`X_target_all` after splitting, hoist the `@tf.custom_gradient` closure to `GradientReversal.__init__`, build `tgt_val_ds` once per model, and release `tf.data` iterators/`stage1`/`stage2` dicts with `gc.collect()` after each model (zero change to math, hyperparameters, or RNG order). |
| K5b | DIAS (stage 11) | `FIX K5` in `multicp_sacp/Model_uncertainty_multicp_sacp.ipynb` updated `MODEL_DIR` and `MODEL_REGISTRY_PATH` to `/kaggle/working/results` and defined `_swap`, but omitted `RESOLVED_MULTIHEAD_MODELS = _swap(RESOLVED_MULTIHEAD_MODELS, _RUN_MH, "_MultiHead")`, so `load_registry_models` still looked under `/kaggle/kin/`. | Added the missing `_swap` assignment on `RESOLVED_MULTIHEAD_MODELS` in the `FIX K5` cell. |
| K8 | all suites DAPM (stages 8, 9, 10) | With `FREEZE_BACKBONE = True`, `dapm/model_training_dapm_full.ipynb` re-evaluated the frozen 3D-CNN / GFNet / ViT `feature_extractor` eagerly 30 times over all source and target patches (`15` Stage-1 + `15` Stage-2 epochs), and Stages 8–10 called `feature_extractor` eagerly row-by-row / column-by-column (rebuilding `tf.data.Dataset` per column in Stage 10), exceeding Kaggle's 12 h limit on CPU for large scenes (Pavia Centre timed out at 12 h in Stage 8). | Pre-extract deterministic frozen features once per backbone when `FREEZE_BACKBONE` is `True` and wrap frozen forward passes in `@tf.function(reduce_retracing=True)` across Stages 8, 9, and 10 (zero change to math, hyperparameters, splits, or RNG order). |
| K9 | all suites spatial Multi-CP (stage 11) | `multicp_sacp/Model_uncertainty_multicp_sacp.ipynb` recomputed `cal_output`, `eval_output`, and full-scene `get_image_multi_head_outputs` inside `for ws in SACP_WINDOW_SIZES:` (4 identical full-scene passes per model, allocating an `(H*W, P_S, P_S, B)` patch array via nested Python loops — `15.2 GB` on DIAS, timing out at 12 h on CPU at `ws=9`). | Extract patches in row chunks via `sliding_window_view` (`batch_size=max(batch_size, 256)`), and cache `(cal_output, eval_output, image_outputs)` once per model before sweeping `SACP_WINDOW_SIZES` (zero change to math, smoothing, quantiles, splits, or RNG order). |

Not changed (reported, owner aware): duplicate notebooks in each suite root (`Model_training.ipynb`
etc.) are v1 copies and are not part of the v2.0 pipeline; the extra model folders of 6-Band / DIAS
(dofa, georsclip, mambahsi, spatialgcn, trials) are out of scope of the 12-notebook pipeline.

## Verification
* `python3 tools/check_notebooks.py`: syntax of every code cell, no v1 bug signature, required v2.0 pieces,
  literal class counts equal the dataset's class count (all 132 pipeline notebooks: OK).
* `python3 tools/dry_run_data.py examples/<suite> <input_root> [--fake-models]`: runs the data loading, shared split
  and alignment check of all 12 notebooks locally (TensorFlow stubbed); with `--fake-models` also checks that
  every stage finds the models of the earlier stages. OK for Indian Pines, Pavia University, Pavia Centre,
  Hisar-3, Hissar-25, ETM, DIAS and 6-Band (372-Band: data too large to fetch locally, static checks only).
* Local (numpy only, seconds): split CP coverage 0.949 at alpha = 0.05; RAPS 0.950; SACP 0.951; Multi-CP
  joint coverage 0.938 at alpha = 0.10 (K = 3); CREDIT AU + EU = TU, lower <= upper; vectorised
  smoothing equals the loop (1e-16).
* Kaggle GPU smoke runs (short epochs) and full runs: see `docs/KAGGLE_RUNS.md`.
