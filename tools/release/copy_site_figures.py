#!/usr/bin/env python3
"""Copy each dataset's report figures (examples/<suite>/report/*.png) into docs/assets/<slug>/ (run before `mkdocs build`)."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in sorted((ROOT / "docs" / "results").glob("*.json")):
    d = json.loads(p.read_text())
    src = ROOT / "examples" / d["suite"] / "report"
    dst = ROOT / "docs" / "assets" / d["slug"]
    dst.mkdir(parents=True, exist_ok=True)
    for f in d.get("report_figures", []):
        shutil.copy2(src / f, dst / f)
    print(f"{d['slug']}: {len(d.get('report_figures', []))} figures")
