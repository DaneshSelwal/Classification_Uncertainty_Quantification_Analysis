#!/usr/bin/env python3
"""Move a run's model weights from Kaggle to Hugging Face without keeping them on disk.

Usage: stream_weights.py <kaggle-cli> <owner/kernel> <suite> [--group N]

Lists the kernel's output, then for every group of N weight files (.keras, .h5, .npy, .npz):
download -> upload as one commit to examples/<suite>/results/models/ -> check path and size on the Hub -> delete locally.
Temporary inference caches (*_chunk_<a>_<b>.npz) are not weights and are skipped. SHA-256 and size of
every uploaded file go into examples/<suite>/results/MODELS_MANIFEST.json; files listed there are
skipped, so the script can be re-run after an interruption.
"""
import hashlib
import json
import re
import shutil
import subprocess
import time
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = "DaneshSelwal/Classification-Uncertainty-Quantification"
ROOT = Path(__file__).resolve().parents[2]
WEIGHT_EXT = (".keras", ".h5", ".npy", ".npz")
CACHE = re.compile(r"_chunk_\d+_\d+\.npz$")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kaggle(cli: str, *a: str) -> str:
    return subprocess.run([cli, *a], capture_output=True, text=True).stdout


def list_names(cli: str, kernel: str) -> list[str]:
    names, tok = [], None
    while True:
        for attempt in range(8):
            out = kaggle(cli, "kernels", "files", kernel, "--page-size", "200", "-v",
                         *(["--page-token", tok] if tok else []))
            if out.startswith("name,") or "\nname," in out:
                break
            time.sleep(30 * (attempt + 1))  # rate limit (429) or network error: wait and ask again
        else:
            sys.exit(f"could not list the files of {kernel} (Kaggle kept refusing)")
        tok = None
        for line in out.splitlines():
            if line.startswith("Next Page Token = "):
                tok = line.split("= ", 1)[1].strip()
            elif "," in line and not line.startswith("name,"):
                names.append(line.split(",", 1)[0])
        if not tok:
            return names


def main() -> None:
    a = sys.argv[1:]
    group = int(a[a.index("--group") + 1]) if "--group" in a else 8
    cli, kernel, suite = a[:3]
    tmp = Path("/private/tmp/claude-501/s/815891784434/scratchpad/w") / kernel.replace("/", "_")
    man_path = ROOT / "examples" / suite / "results" / "MODELS_MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {
        "note": "Model weights of this run, stored on Hugging Face under examples/<dataset>/results/models/ (not on GitHub).",
        "files": []}
    done = {Path(f["path"]).name for f in man["files"]}
    listing = list_names(cli, kernel)
    if not listing:
        sys.exit(f"{kernel}: empty file listing, not marking anything as done")
    names = sorted({n for n in listing
                    if n.endswith(WEIGHT_EXT) and not CACHE.search(n) and n not in done})
    print(f"{suite} <- {kernel}: {len(names)} weight files to move (groups of {group})", flush=True)
    api = HfApi()
    for i in range(0, len(names), group):
        chunk = names[i:i + group]
        tmp.mkdir(parents=True, exist_ok=True)
        pattern = "(^|/)(" + "|".join(re.escape(n) for n in chunk) + ")$"     # one request per group
        for attempt in range(10):
            out = subprocess.run([cli, "kernels", "output", kernel, "-p", str(tmp), "-q", "--file-pattern", pattern],
                                 capture_output=True, text=True)
            got = {p.name for p in tmp.rglob("*") if p.is_file() and p.stat().st_size > 0
                   and not p.name.endswith(".kaggle-partial")}
            if not re.search(r"aborted|error|timed out|reset|Max retries|429 Client|Too Many Requests",
                             out.stdout + out.stderr, re.I) and set(chunk) <= got:
                break                                       # no error and every file of the group arrived
            print(f"  retry {attempt + 1} (group {i // group + 1})", flush=True)
            time.sleep(min(30 * (attempt + 1), 300))      # Kaggle answers 429 when asked too often: back off
        files = [p for p in tmp.rglob("*") if p.is_file() and p.name.endswith(WEIGHT_EXT)
                 and p.stat().st_size > 0 and not p.name.endswith(".kaggle-partial")]
        if not files:
            print(f"  ! nothing downloaded for {chunk}", flush=True)
            continue
        entries, ops = [], []
        for p in files:
            rel = p.relative_to(tmp)
            rel = rel.relative_to("models") if rel.parts[0] == "models" else rel
            dest = f"examples/{suite}/results/models/{rel.as_posix()}"     # same layout as GitHub
            entries.append({"path": f"models/{rel.as_posix()}", "sha256": sha256(p), "bytes": p.stat().st_size,
                            "kernel": kernel})
            ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)))
        mb = sum(e["bytes"] for e in entries) / 1e6
        print(f"  [{i // group + 1}/{-(-len(names) // group)}] uploading {len(ops)} files, {mb:.0f} MB", flush=True)
        for attempt in range(6):           # network errors (or a pause during a GitHub push): wait and retry
            try:
                api.create_commit(repo_id=REPO, repo_type="model", operations=ops,
                                  commit_message=f"{suite}: model weights from {kernel} ({i // group + 1})")
                break
            except Exception as e:  # noqa: BLE001
                print(f"  upload failed ({type(e).__name__}), retry {attempt + 1} in {60 * (attempt + 1)} s", flush=True)
                time.sleep(60 * (attempt + 1))
        else:
            sys.exit(f"  ! upload kept failing; local files kept in {tmp}")
        remote = {e.path: e.size for e in api.list_repo_tree(REPO, path_in_repo=f"examples/{suite}/results/models",
                                                             recursive=True) if getattr(e, "size", None) is not None}
        bad = [e for e in entries if remote.get(f"examples/{suite}/results/{e['path']}") != e["bytes"]]
        if bad:
            sys.exit(f"  ! not confirmed on the Hub: {bad[0]['path']}; local files kept in {tmp}")
        known = {f["path"] for f in man["files"]}
        man["files"] += [e for e in entries if e["path"] not in known]
        man["files"].sort(key=lambda f: f["path"])
        man_path.parent.mkdir(parents=True, exist_ok=True)
        man_path.write_text(json.dumps(man, indent=1) + "\n")
        shutil.rmtree(tmp)
        print(f"  confirmed and deleted locally ({mb:.0f} MB)", flush=True)
    print(f"WEIGHTS DONE {suite} {kernel}: {len(man['files'])} files in MODELS_MANIFEST.json", flush=True)


if __name__ == "__main__":
    main()
