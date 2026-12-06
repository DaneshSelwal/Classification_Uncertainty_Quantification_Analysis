"""Build a Kaggle GPU *script* job that runs the 12 v2.0 notebooks of one dataset suite in order
with papermill (no pre-trained weights are downloaded: every model is trained in the run).

usage: make_suite_kernel.py <suite_dir> <out_dir> <account> [--smoke] [--cpu] [--stages 0,1,...]
The Kaggle dataset of the suite and its file-name map come from tools/kaggle/suites.json.
Datasets store files under tokens (k001.mat ...): the job builds a read-only mirror of /kaggle/input
at /kaggle/kin (symlinks, plus links under the real file names) and points the notebooks at it.

--smoke : shrink epochs / ensemble size / samples so every stage runs end-to-end in minutes.
          (Only run-length settings change; no maths is touched.)
Every executed notebook (with outputs, also when a cell fails) and stage_status.json are saved
to /kaggle/working/output. A stage that fails does not stop the later stages.
"""
import base64, io, json, os, sys, tarfile

PIPELINE = [
    (0, "baseline/model_training.ipynb"),
    (1, "baseline/model_uncertainty_comparison.ipynb"),
    (2, "sacp/model_sacp_comparison.ipynb"),
    (3, "ensemble/model_training_ensembles.ipynb"),
    (4, "credit/model_training_credit.ipynb"),
    (5, "ensemble/model_uncertainty_credal_ensemble.ipynb"),
    (6, "multi_cp/model_training_multihead.ipynb"),
    (7, "multi_cp/model_uncertainty_multicp.ipynb"),
    (8, "dapm/model_training_dapm_full.ipynb"),
    (9, "dapm/model_uncertainty_dapm_full.ipynb"),
    (10, "dapm/Model_uncertainty_dapm_cp.ipynb"),
    (11, "multicp_sacp/Model_uncertainty_multicp_sacp.ipynb"),
]
# run-length settings only (regex on a whole line at top level) -> smoke values
SMOKE_RULES = [
    (r"^EPOCHS(\s*)=\s*\d+", "EPOCHS = 2"),
    (r"^STUDENT_EPOCHS(\s*)=\s*\d+", "STUDENT_EPOCHS = 2"),
    (r"^STAGE1_EPOCHS(\s*)=\s*\d+", "STAGE1_EPOCHS = 3"),
    (r"^STAGE2_EPOCHS(\s*)=\s*\d+", "STAGE2_EPOCHS = 3"),
    (r"^MAX_TARGET_UNLABELED(\s*)=\s*\d+", "MAX_TARGET_UNLABELED = 2000"),
    (r"^N_SAMPLES(\s*)=\s*\d+", "N_SAMPLES = 5"),
    (r"^M(\s*)=\s*\d+", "M = 2"),
    (r"^epoch(\s*)=\s*\d+", "epoch = 2"),
    (r"^Min_trainable_epoch(\s*)=\s*\d+", "Min_trainable_epoch = 1"),
    (r"^SACP_WINDOW_SIZES(\s*)=\s*\[[^\]]*\]", "SACP_WINDOW_SIZES = [3, 5]"),
]

args = sys.argv[1:]
smoke = "--smoke" in args; args = [a for a in args if a != "--smoke"]
cpu = "--cpu" in args; args = [a for a in args if a != "--cpu"]   # no GPU (when GPU quota is used up)
stages_cli = "--stages" in args
if stages_cli:
    i = args.index("--stages"); stages = [int(s) for s in args[i + 1].split(",")]; del args[i:i + 2]
else:
    stages = list(range(12))
ks_cli = "--kernel-sources" in args
if ks_cli:
    i = args.index("--kernel-sources"); kernel_sources = [s for s in args[i + 1].split(",") if s]; del args[i:i + 2]
else:
    kernel_sources = []
suite_dir, out_dir, account = args
suite = os.path.basename(os.path.normpath(suite_dir))
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, "..", ".."))
_cont_path = os.path.join(_here, "continuations.json")
initial_status, initial_minutes = [], 0.0
if not smoke and os.path.exists(_cont_path):
    _cont = json.load(open(_cont_path)).get(suite)
    if _cont:
        if not stages_cli and "stages" in _cont: stages = [int(s) for s in _cont["stages"]]
        if not ks_cli and "kernel_sources" in _cont: kernel_sources = list(_cont["kernel_sources"])
        if not cpu and _cont.get("cpu"): cpu = True
        if "prior_status_file" in _cont:
            _psfs = _cont["prior_status_file"]
            if isinstance(_psfs, str): _psfs = [_psfs]
            for _rel_psf in _psfs:
                _psf = os.path.join(_root, _rel_psf)
                if os.path.exists(_psf):
                    _psd = json.load(open(_psf))
                    for _s in _psd.get("stages", []):
                        if _s.get("ok") and _s.get("stage") not in stages and all(x["stage"] != _s["stage"] for x in initial_status):
                            initial_status.append(_s)
                            initial_minutes += float(_s.get("minutes", 0.0))
_cfg = json.load(open(os.path.join(_here, "suites.json")))[suite]
dataset, FILE_MAP = _cfg["dataset"][account], _cfg["files"]
os.makedirs(out_dir, exist_ok=True)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for _, rel in PIPELINE:
        nb = json.load(open(os.path.join(suite_dir, rel)))   # old outputs are not needed to run
        for c in nb["cells"]:
            if c["cell_type"] == "code": c["outputs"], c["execution_count"] = [], None
        data = json.dumps(nb).encode(); ti = tarfile.TarInfo(rel); ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
payload = base64.b64encode(buf.getvalue()).decode()

run_py = f'''# v2.0 suite runner: {suite} | smoke={smoke} | stages={stages}
import base64, io, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path
SUITE, SMOKE, STAGES = {suite!r}, {smoke!r}, {stages!r}
KERNEL_SOURCES = {kernel_sources!r}
DS_SLUG = {dataset.split("/")[-1]!r}
PIPELINE = {PIPELINE!r}
SMOKE_RULES = {SMOKE_RULES!r}
FILE_MAP = {FILE_MAP!r}
W = Path("/kaggle/working"); SRC = Path("/kaggle/tmp_suite"); OUT = W / "output"
OUT.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode({payload!r})), mode="r:gz").extractall(SRC)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "papermill", "xlsxwriter", "openpyxl"], check=True)
KIN = Path("/kaggle/kin")
_ds_dirs = [d for d in Path("/kaggle/input").rglob(DS_SLUG) if d.is_dir()]
IN_DS = _ds_dirs[0] if _ds_dirs else Path("/kaggle/input")
for p in IN_DS.rglob("*"):
    if p.is_file():
        q = KIN / p.relative_to("/kaggle/input"); q.parent.mkdir(parents=True, exist_ok=True)
        if not q.exists(): q.symlink_to(p)
        if p.name in FILE_MAP and not (q.parent / FILE_MAP[p.name]).exists():
            (q.parent / FILE_MAP[p.name]).symlink_to(p)
prior_status, prior_minutes = {initial_status!r}, {round(initial_minutes, 2)!r}
if KERNEL_SOURCES:
    for ks in KERNEL_SOURCES:
        kslug = ks.split("/")[-1]
        kroot = Path("/kaggle/input") / kslug
        if not kroot.exists():
            m = [d for d in Path("/kaggle/input").rglob(f"*{{kslug}}*") if d.is_dir()]
            if m: kroot = m[0]
        if kroot.exists():
            st_f = kroot / "output/stage_status.json"
            if st_f.exists() and not prior_status:
                st_data = json.loads(st_f.read_text())
                prior_minutes += float(st_data.get("total_minutes", 0.0))
                for s in st_data.get("stages", []):
                    if s.get("ok") and s.get("stage") not in STAGES and all(x["stage"] != s["stage"] for x in prior_status):
                        prior_status.append(s)
            copied = 0
            skip_exec = tuple(f"EXECUTED_{{st:02d}}_" for st in STAGES)
            for p in kroot.rglob("*"):
                if not p.is_file(): continue
                rel = p.relative_to(kroot)
                if rel.name.endswith(".log") or rel.as_posix() == "output/stage_status.json" or rel.name.startswith(skip_exec): continue
                dst = W / rel; dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists(): shutil.copyfile(p, dst); copied += 1
            print(f"kernel_source {{ks}} -> copied {{copied}} files into {{W}} (prior_stages={{[x['stage'] for x in prior_status]}})")
        else:
            print(f"WARNING: kernel_source {{ks}} not found under /kaggle/input: {{sorted(p.name for p in Path('/kaggle/input').iterdir())}}")
# Colab-written notebooks (DIAS, 6-Band): /content/drive/My Drive/Classification -> /kaggle/working,
# with data/ holding links to every input file (removed again at the end, so they are not saved as output)
COLAB_ROOT = Path("/content/drive/My Drive/Classification")
USES_COLAB = any("/content/drive" in (SRC / rel).read_text() for _, rel in PIPELINE)
if USES_COLAB:
    COLAB_ROOT.parent.mkdir(parents=True, exist_ok=True)
    if not COLAB_ROOT.exists(): COLAB_ROOT.symlink_to(W)
    (W / "data").mkdir(exist_ok=True)
    for q in KIN.rglob("*"):
        if not q.is_dir() and not (W / "data" / q.name).exists(): (W / "data" / q.name).symlink_to(q.resolve())
    print("colab root ->", W, "| data/:", sorted(x.name for x in (W / "data").iterdir()))
COLAB_STUB = 'drive = __import__("types").SimpleNamespace(mount=lambda *a, **k: print("Kaggle runner: drive.mount skipped"))'
print("input mirror:", sorted(str(x.relative_to(KIN)) for x in KIN.rglob("*") if not x.is_dir())[:20])
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "CPU mode (no nvidia-smi)")

def smoke_patch(path):
    nb = json.load(open(path)); n = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code": continue
        s = "".join(c["source"]).replace("/kaggle/input", "/kaggle/kin")
        s = s.replace("TRUSTED_MODEL_ROOTS = [", 'TRUSTED_MODEL_ROOTS = [Path("/kaggle/" + "input"), Path("/kaggle/working"), ')
        s = s.replace("from google.colab import drive", COLAB_STUB)
        if not SMOKE:
            c["source"] = s.splitlines(keepends=True); continue
        for pat, new in SMOKE_RULES:
            s, k = re.subn(pat, new, s, flags=re.M); n += k
        c["source"] = s.splitlines(keepends=True)
    json.dump(nb, open(path, "w"), indent=1)
    return n

status, T0, ran_this_session = list(prior_status), time.time(), 0
for st, rel in PIPELINE:
    if st not in STAGES: continue
    el_m = (time.time() - T0) / 60
    if ran_this_session > 0 and ((st == 8 and el_m > 390) or ({cpu!r} and el_m > 360) or el_m > 450):
        print(f"DEFERRED before stage {{st}} at {{el_m:.1f}} min to stay safely under Kaggle 12h limit; checkpointing outputs.")
        break
    src = SRC / rel
    n = smoke_patch(src)
    out = OUT / ("EXECUTED_%02d_" % st + Path(rel).name)
    t0 = time.time()
    print("\\n" + "=" * 70 + f"\\nSTAGE {{st}}: {{rel}}  (smoke overrides: {{n}})\\n" + "=" * 70, flush=True)
    r = subprocess.run([sys.executable, "-m", "papermill", str(src), str(out), "--cwd", str(W),
                        "-k", "python3", "--log-output", "--request-save-on-cell-execute",
                        "--autosave-cell-every", "60"])
    mins = (time.time() - t0) / 60
    ran_this_session += 1
    status = [x for x in status if x["stage"] != st]
    status.append({{"stage": st, "notebook": rel, "ok": r.returncode == 0, "minutes": round(mins, 2)}})
    status.sort(key=lambda x: x["stage"])
    print(f"STAGE {{st}} {{'OK' if r.returncode == 0 else 'FAILED'}} in {{mins:.1f}} min", flush=True)
    json.dump({{"suite": SUITE, "smoke": SMOKE, "stages": status,
               "total_minutes": round(prior_minutes + (time.time() - T0) / 60, 2)}}, open(OUT / "stage_status.json", "w"), indent=1)

if USES_COLAB:
    for q in (W / "data").iterdir():
        if q.is_symlink(): q.unlink()
for _cp in list(W.rglob("chunk_outputs/*.npz")): _cp.unlink()
if SMOKE:   # smoke runs keep notebooks + tables only (no model weights) to keep the output small
    for p in W.rglob("*.keras"): p.unlink()
    for p in W.rglob("*.h5"): p.unlink()
print("\\nSUMMARY"); [print(s) for s in status]
print("RUN_STATUS:", "OK" if all(s["ok"] for s in status) else "FAILED", f"total {{(time.time() - T0) / 60:.1f}} min")
'''
open(os.path.join(out_dir, "run.py"), "w").write(run_py)
meta = {"id": "PLACEHOLDER/placeholder", "title": "placeholder", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": False,
        "enable_gpu": not cpu, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [dataset], "kernel_sources": kernel_sources, "competition_sources": [], "model_sources": []}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=1)
print("built", out_dir, "| suite", suite, "| smoke", smoke, "| cpu", cpu, "| stages", stages, "|", len(payload) // 1024, "KB")
