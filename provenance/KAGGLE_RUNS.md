# Kaggle runs (version2.0)

* Every run is named `CLA<DD>_<MM>_<YYYY>_<HH>_<MM>` = local push time (slug `cla<dd>-<mm>-<yyyy>-<hh>-<mm>`).
* At most one push per minute, shared with the regression project (common lock, both registries checked):
  `tools/kaggle/queue_push.sh "<note>" <job_dir>`.
* Job = one dataset suite, 12 notebooks in order, GPU + internet, no pre-trained weights:
  `python3 tools/kaggle/make_suite_kernel.py examples/<suite> <job_dir> <kaggle_dataset> [--smoke]`.
  `--smoke` only shortens run length (epochs, ensemble size M = 2, diffusion samples, SACP windows 3/5).
* Accounts: **daneshselwal** is the main account; it owns all 11 datasets (all **public**) and runs nothing.
  Runs go only to **daneshjangra** and **sujalml** (tokens: `~/Documents/agy/kaggle-cli/kaggle-jangra`, `kaggle-sujal`),
  2 GPU sessions each. Run kernels are **public** (`is_private: false`).
* GPU budget: `tools/kaggle/gpu_ledger.sh` appends the weekly GPU use of both accounts to
  `docs/gpu_ledger.tsv`. (The API reports `totalTimeAllowed` = 6 h, but daneshjangra already shows
  22.8 h used, so the real weekly allowance is higher; the Kaggle settings page is authoritative.)
  The real weekly limit is 30 h per account (Kaggle push error). A push is refused when used hours plus the
  time reserved for running sessions plus the new session would exceed 30 h, so a long full run may have to
  wait until another run on that account finishes.
* All runs: `docs/run_registry.tsv` (code name, slug, suite, job, push time, kind, status).

* `--cpu` builds a CPU-only job (for when the GPU quota is used up).
* DIAS and 6-Band notebooks were written for Colab: the runner turns `drive.mount` into a no-op and maps
  `/content/drive/My Drive/Classification` to `/kaggle/working` with `data/` linking the input files.
* Embedded notebooks are stripped of their old outputs (papermill writes new ones).

* Unattended: `python3 tools/kaggle/run_plan.py` works through `docs/run_plan.tsv` (see `agy.md`).
* Local checks before a run: `tools/check_notebooks.py`, `tools/dry_run_data.py`.

Workflow per suite: smoke run -> all 12 stages OK -> full run -> verify tables -> commit results.

## Results (full runs)

| Suite | Run | Stages | Split CP coverage (AlexNet / GFNet / ViT) | Notes |
|---|---|---|---|---|
| Indian Pines | CLA23_11_2026_01_04 | 12/12 OK, 216 min | 0.947 / 0.957 / 0.955 | SACP 0.91-0.98, Multi-CP 0.98-1.00; ClassCond / RC3P AlexNet 0.885 / 0.892; 4 of 16 classes without evaluation pixels |
| ETM 108 Multispectral | CLA28_11_2026_19_39 | 12/12 OK, 186 min | 0.949 / 0.975 / 0.970 | RAPS 0.945-0.965, ClassCond 0.942-0.959, RC3P 0.950-0.957, SACP 0.935-0.970, Multi-CP 0.973-0.983; split alignment verified |
| Pavia University | CLA28_11_2026_19_40 | 12/12 OK, 557 min | 0.919 / 0.913 / 0.906 | RAPS 0.913-0.932, ClassCond 0.919-0.932, RC3P 0.923-0.931, SACP 0.900-0.940, Multi-CP 0.955-0.985; split alignment verified |
| Achla Multi-Temporal SAR | CLA28_11_2026_22_52 | 12/12 OK, 391 min | 0.966 / 0.976 / 0.955 | RAPS 0.948-0.983, ClusteredCP 0.958-0.969, ClassCond 0.919-0.935, Multi-CP 0.912-0.992; split alignment verified |
| 6-Band Multispectral | CLA29_11_2026_05_34 | 12/12 OK, 275 min | 0.970 / 0.958 / 0.954 | RAPS 0.933-0.968, ClassCond 0.944-0.970, RC3P 0.940-0.970, DAPM-CP 0.929-0.977, MultiCP-SACP 0.964-1.000; split alignment verified (12/12) |
| Hissar-25 Hyperspectral | CLA28_11_2026_19_42 | 12/12 OK, 692 min | 0.919 / 0.948 / 0.938 | RAPS 0.922-0.941, ClusteredCP 0.924-0.947, SACP 0.908-0.942, Multi-CP 0.959-0.984, MultiCP-SACP 0.962-0.985; split alignment verified (12/12) |
| 372-Band Hyperspectral | CLA29_11_2026_05_08 | 12/12 OK, 550 min | 0.980 / 0.949 / 0.932 | RAPS 0.922-0.964, SACP 0.930-0.975, Multi-CP 0.953-0.985, MultiCP-SACP 0.953-0.989; AlexNet ClassCond/RC3P 0.815/0.837; split alignment verified (12/12) |
| DIAS Hyperspectral | CLA30_11_2026_09_02 | 12/12 OK, 1232 min | 0.956 / 0.955 / 0.948 | RAPS 0.942-0.954, ClusteredCP 0.914-0.946, SACP 0.925-0.958, Multi-CP 0.960-0.988, DAPM-CP 0.927-0.957, MultiCP-SACP 0.955-0.990; split alignment verified (12/12) |
| Pavia Centre | CLA30_11_2026_13_49 | 12/12 OK, 2415 min | 0.930 / 0.925 / 0.952 | RAPS 0.935-0.943, ClusteredCP 0.920-0.952, SACP 0.933-0.941, Multi-CP 0.960-0.985, DAPM-CP 0.923-0.945, MultiCP-SACP 0.953-0.984; split alignment verified (12/12) |
| Planet Data Hisar | CLA06_12_2026_03_32 | 12/12 OK, 2063 min | 0.956 / 0.947 / 0.950 | RAPS 0.946-0.957, ClusteredCP 0.946-0.954, SACP 0.947-0.958, Multi-CP 0.983-0.991, DAPM-CP 0.944-0.954, MultiCP-SACP 0.982-0.989; split alignment verified (12/12) |
| Hisar 3-Date Multi-Temporal | CLA06_12_2026_07_16 | 12/12 OK, 2032 min | 0.947 / 0.946 / 0.949 | RAPS 0.947-0.950, ClusteredCP 0.944-0.953, SACP 0.937-0.952, Multi-CP 0.985-0.991, DAPM-CP 0.947-0.955, MultiCP-SACP 0.983-0.990; split alignment verified (12/12) |
