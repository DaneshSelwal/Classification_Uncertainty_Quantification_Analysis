#!/usr/bin/env python3
"""Check every examples/*/results/MANIFEST.json: each file marked 'github' exists with the recorded SHA-256."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
bad = n = 0
for man in sorted(ROOT.glob("examples/*/results/MANIFEST.json")):
    for f in json.loads(man.read_text())["files"]:
        if not f["github"]:
            continue
        n += 1
        p = man.parent / f["path"]
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
            bad += 1
            print(f"MISMATCH {p.relative_to(ROOT)}")
print(f"{n} files checked, {bad} mismatches")
sys.exit(1 if bad else 0)
