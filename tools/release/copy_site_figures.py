#!/usr/bin/env python3
"""Copy the figures referenced by docs/results/<slug>.json into docs/assets/<slug>/ (run before `mkdocs build`)."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in sorted((ROOT / "docs" / "results").glob("*.json")):
    d = json.loads(p.read_text())
    src_root = ROOT / "examples" / d["suite"] / "results"
    for rel in d.get("figures", []):
        dst = ROOT / "docs" / "assets" / d["slug"] / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_root / rel, dst)
    print(f"{d['slug']}: {len(d.get('figures', []))} figures")
