#!/usr/bin/env python3
"""Extract the figures a run produced but did not save as separate PNG files.

Two sources, both byte-exact (the PNG bytes are written out unchanged):
  * executed notebooks : every ``image/png`` cell output
        -> figures/notebooks/<notebook-stem>/cell<NN>_<k>.png
  * Excel reports      : every picture embedded in a worksheet
        -> figures/reports/<workbook-stem>/<sheet>_<k>.png

Usage: extract_figures.py <run_dir> [<run_dir> ...]
       where <run_dir> contains executed_notebooks/ and optionally reports/ (see organize_run.py).
"""
from __future__ import annotations

import base64
import json
import posixpath
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[:80]


def from_notebook(nb_path: Path, out: Path) -> int:
    nb = json.loads(nb_path.read_text())
    n = 0
    for i, cell in enumerate(nb.get("cells", [])):
        k = 0
        for o in cell.get("outputs", []):
            data = o.get("data", {}).get("image/png")
            if not data:
                continue
            k += 1
            raw = base64.b64decode("".join(data) if isinstance(data, list) else data)
            dst = out / nb_path.stem / f"cell{i:02d}_{k}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            n += 1
    return n


def _rels(z: zipfile.ZipFile, part: str) -> dict[str, str]:
    p = PurePosixPath(part)
    rel = p.parent / "_rels" / (p.name + ".rels")
    if str(rel) not in z.namelist():
        return {}
    xml = z.read(str(rel)).decode("utf8")
    out = {}
    for tag in re.findall(r"<Relationship [^>]*>", xml):
        rid = re.search(r'Id="([^"]+)"', tag)
        target = re.search(r'Target="([^"]+)"', tag)
        if rid and target:
            t = target.group(1)
            full = t.lstrip("/") if t.startswith("/") else posixpath.normpath(str(p.parent / t))
            out[rid.group(1)] = full
    return out


def from_workbook(xlsx: Path, out: Path) -> int:
    n = 0
    with zipfile.ZipFile(xlsx) as z:
        wb = z.read("xl/workbook.xml").decode("utf8")
        wb_rels = _rels(z, "xl/workbook.xml")
        sheets = re.findall(r'<sheet [^>]*name="([^"]+)"[^>]*r:id="([^"]+)"', wb)
        for sheet_name, rid in sheets:
            sheet_part = wb_rels.get(rid)
            if not sheet_part:
                continue
            for drawing in [t for t in _rels(z, sheet_part).values() if "/drawings/" in t]:
                if drawing not in z.namelist():
                    continue
                d_rels = _rels(z, drawing)
                order = re.findall(r'r:embed="([^"]+)"', z.read(drawing).decode("utf8"))
                for k, emb in enumerate(order, 1):
                    media = d_rels.get(emb)
                    if not media or media not in z.namelist():
                        continue
                    ext = PurePosixPath(media).suffix or ".png"
                    dst = out / safe(xlsx.stem) / f"{safe(sheet_name)}_{k}{ext}"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(z.read(media))
                    n += 1
    return n


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        nb_n = sum(from_notebook(p, run / "figures" / "notebooks")
                   for p in sorted((run / "executed_notebooks").glob("*.ipynb")))
        xl_n = sum(from_workbook(p, run / "figures" / "reports")
                   for p in sorted((run / "reports").rglob("*.xlsx")) if (run / "reports").exists())
        print(f"{run}: {nb_n} notebook figures, {xl_n} report figures")


if __name__ == "__main__":
    main()
