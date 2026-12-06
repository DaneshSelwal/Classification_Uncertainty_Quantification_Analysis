#!/usr/bin/env python3
"""Build the per-dataset README (GitHub) and website page (GitHub Pages) from a run's tables.

Every number is read from the CSV / JSON files the Kaggle run wrote (examples/<suite>/results/),
nothing is typed by hand. Figures are referenced from results/figures/.

Usage: build_pages.py [suite ...]        (default: every suite that has results/)
Writes : examples/<suite>/README.md
         docs/datasets/<slug>.md            (+ docs/results/<slug>.json for the overview page)
"""
from __future__ import annotations

import csv
import json
import math
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = json.loads((ROOT / "tools/release/datasets.json").read_text())
HF = "https://huggingface.co/DaneshSelwal/Classification-Uncertainty-Quantification"
GH = "https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis"
MODELS = [("AlexNet_CNN", "AlexNet"), ("GFNet", "GFNet"), ("ViT_UNet", "ViT")]
CP_METHODS = [("SplitConformal", "Split CP"), ("RAPS", "RAPS"), ("ClassConditionalConformal", "Class-conditional CP"),
              ("ClusteredConformal", "Clustered CP"), ("RC3P", "RC3P")]


# ---------------------------------------------------------------- helpers
def find(res: Path, name: str) -> Path | None:
    hits = sorted((res / "tables").rglob(name), key=lambda p: (len(p.parts), str(p)))
    return hits[0] if hits else None


def rows(res: Path, name: str) -> list[dict]:
    p = find(res, name)
    if not p:
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def f3(x) -> str:
    v = num(x)
    return "–" if math.isnan(v) else f"{v:.3f}"


def f2(x) -> str:
    v = num(x)
    return "–" if math.isnan(v) else f"{v:.2f}"


def model_key(name: str) -> str | None:
    n = name.replace(" ", "_").lower()
    for key, short in MODELS:
        if n.startswith(key.lower()) or n == short.lower() or n.startswith(short.lower() + "_"):
            return short
    if n.startswith("alexnet"):
        return "AlexNet"
    if n.startswith("vit"):
        return "ViT"
    return None


def note(title: str, text: str, site: bool) -> str:
    """Admonition on the website, block quote on GitHub."""
    if site:
        return f'!!! note "{title}"\n    ' + text + "\n"
    return f"> **{title}.** {text}\n"


def table(header: list[str], body: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


# ---------------------------------------------------------------- sections
class _HtmlTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append(self._cell.strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data


def baseline_summary(res: Path) -> list[dict]:
    """The baseline summary table exactly as stage 00 displayed it (first DataFrame with test_ece_15bin).

    The run's own classification_summary.csv / *_classification_report.json at the top level of the
    Kaggle output were later overwritten by stage 03 with ensemble-member results, so the notebook
    output is the authoritative source for the baseline models."""
    nb = res / "executed_notebooks" / "00_baseline_training.ipynb"
    if not nb.exists():
        return []
    for c in json.loads(nb.read_text())["cells"]:
        for o in c.get("outputs", []):
            html = "".join(o.get("data", {}).get("text/html", []))
            if "test_ece_15bin" in html:
                p = _HtmlTable()
                p.feed(html)
                header = next(r for r in p.rows if "test_accuracy" in r)
                out = []
                for r in p.rows[p.rows.index(header) + 1:]:
                    if len(r) == len(header) + 1:      # leading index column
                        r = r[1:]
                    if len(r) == len(header):
                        out.append(dict(zip(header, r)))
                return out
    return []


def classification(res: Path) -> tuple[str, dict]:
    body, data = [], {}
    by = {r["model"]: r for r in baseline_summary(res)}
    for key, short in MODELS:
        s = by.get(key)
        if not s:
            continue
        data[short] = {k: num(s.get(v)) for k, v in (("accuracy", "test_accuracy"), ("macro_f1", "macro_f1"),
                                                       ("kappa", "kappa"), ("ece", "test_ece_15bin"),
                                                       ("nll", "test_nll"), ("brier", "test_brier"))}
        body.append([short, f3(s.get("test_accuracy")), f3(s.get("macro_f1")), f3(s.get("kappa")),
                     f3(s.get("test_nll")), f3(s.get("test_brier")), f3(s.get("test_ece_15bin"))])
    if not body:
        return "", data
    return ("Held-out pixels (calibration ∪ evaluation), best validation checkpoint. Values as displayed by "
            "`00_baseline_training.ipynb`.\n\n"
            + table(["Model", "Accuracy", "Macro F1", "Cohen's κ", "NLL", "Brier", "ECE (15 bins)"], body)), data


def conformal(res: Path) -> tuple[str, dict]:
    rs = rows(res, "summary_metrics.csv")
    by = {(r["method"], model_key(r["model_name"])): r for r in rs}
    body, data = [], {}
    for meth, label in CP_METHODS:
        cells = []
        for _, short in MODELS:
            r = by.get((meth, short))
            cells.append(f"{f3(r['empirical_coverage'])} / {f2(r['avg_set_size'])}" if r else "–")
            if r:
                data.setdefault(label, {})[short] = {"coverage": num(r["empirical_coverage"]),
                                                     "set_size": num(r["avg_set_size"])}
        if any(c != "–" for c in cells):
            body.append([label] + cells)
    target = f3(rs[0]["target_coverage"]) if rs else "0.950"
    if not body:
        return "", data
    return (f"Target coverage **{target}** (α = {1 - num(target):.2f}). Each cell: empirical coverage / average set size "
            "on the held-out evaluation pixels.\n\n" + table(["Method", "AlexNet", "GFNet", "ViT"], body)), data


def sacp(res: Path) -> tuple[str, dict]:
    rs = rows(res, "sacp_all_windows_summary.csv")
    if not rs:      # older runs wrote one file per window only
        rs = [r for w in (3, 5, 7, 9, 11) for r in rows(res, f"summary_metrics_SACP_ws{w}.csv")]
    if not rs:
        return "", {}
    wins = sorted({int(num(r["window_size"])) for r in rs if not math.isnan(num(r.get("window_size")))})
    by = {(model_key(r["model_name"]), int(num(r["window_size"]))): r for r in rs if r.get("method") == "SACP"}
    body, data = [], {}
    for _, short in MODELS:
        cells = []
        for w in wins:
            r = by.get((short, w))
            cells.append(f"{f3(r['empirical_coverage'])} / {f2(r['avg_set_size'])}" if r else "–")
            if r:
                data.setdefault(short, {})[w] = {"coverage": num(r["empirical_coverage"]), "set_size": num(r["avg_set_size"])}
        body.append([short] + cells)
    return table(["Model"] + [f"window {w}×{w}" for w in wins], body), data


def multicp(res: Path) -> tuple[str, dict]:
    rs = rows(res, "multicp_summary_metrics.csv")
    if not rs:
        return "", {}
    body, data = [], {}
    for r in rs:
        short = model_key(r.get("model_name") or r.get("model_key", ""))
        body.append([short or r.get("model_name", ""), r.get("scoring_method", ""), f3(r["empirical_coverage"]),
                     f2(r["avg_set_size"]), f3(r.get("uncertain_pixel_rate"))])
        data.setdefault(r.get("scoring_method", ""), {})[short] = {"coverage": num(r["empirical_coverage"]),
                                                                   "set_size": num(r["avg_set_size"])}
    return table(["Model", "Score", "Joint coverage", "Avg set size", "Uncertain-pixel rate (scene)"], body), data


def credal(res: Path) -> tuple[str, dict]:
    body, data = [], {}
    for fname, label in (("CreDE_Credal_Coverage_Overall.csv", "CreDE"),
                         ("credit_credal_coverage_overall.csv", "CREDIT")):
        for r in rows(res, fname):
            short = model_key(r.get("Model", ""))
            body.append([label, short or r.get("Model", ""), f3(r.get("Overall_Empirical_Coverage")),
                         f2(r.get("Average_Set_Size")), f3(r.get("Mean_Class_Coverage"))])
            data.setdefault(label, {})[short] = {"coverage": num(r.get("Overall_Empirical_Coverage")),
                                                 "set_size": num(r.get("Average_Set_Size"))}
    if not body:
        return "", data
    return ("Credal sets by interval dominance (a class stays unless another class is certainly better). "
            "These sets carry **no coverage guarantee**; they are reported for comparison.\n\n"
            + table(["Method", "Model", "Coverage", "Avg set size", "Mean class coverage"], body)), data


def dapm(res: Path) -> tuple[str, dict]:
    body, data = [], {}
    for r in rows(res, "dapm_full_summary_metrics.csv"):
        short = model_key(r.get("model_name", ""))
        body.append([short or "", f3(r.get("overall_accuracy_labeled")), f3(r.get("uncertain_rate")),
                     f3(r.get("mean_per_class_accuracy"))])
        data.setdefault("full", {})[short] = {"accuracy": num(r.get("overall_accuracy_labeled")),
                                              "uncertain_rate": num(r.get("uncertain_rate"))}
    txt = ""
    if body:
        txt += ("Diffusion-based DAPM, 30 posterior draws per pixel; a pixel is *uncertain* when more than 5 % of the "
                "draws change its predicted class (flip rate).\n\n"
                + table(["Backbone", "Accuracy (held-out)", "Uncertain-pixel rate", "Mean class accuracy"], body))
    cp = rows(res, "dapm_conformal_summary_metrics.csv")
    if cp:
        b2 = []
        for r in cp:
            short = model_key(r.get("model_name", ""))
            b2.append([short or "", r.get("method", ""), f3(r.get("empirical_coverage")), f2(r.get("avg_set_size"))])
            data.setdefault("conformal", {}).setdefault(r.get("method", ""), {})[short] = {
                "coverage": num(r.get("empirical_coverage")), "set_size": num(r.get("avg_set_size"))}
        txt += "\n\n**Conformal prediction on DAPM probabilities**\n\n" + table(["Backbone", "Method", "Coverage", "Avg set size"], b2)
    return txt, data


def split_info(res: Path) -> str:
    nb = res / "executed_notebooks" / "00_baseline_training.ipynb"
    if not nb.exists():
        return ""
    txt = "\n".join("".join(o.get("text", "")) for c in json.loads(nb.read_text())["cells"]
                    if c.get("cell_type") == "code" for o in c.get("outputs", []) if "text" in o)
    for line in txt.splitlines():
        if line.startswith("Split mode:"):
            return line.strip()
    return ""


# ---------------------------------------------------------------- figures
def _cell_with(nb: Path, marker: str) -> int | None:
    """Index of the first code cell whose source contains `marker` and that displayed images."""
    if not nb.exists():
        return None
    for i, c in enumerate(json.loads(nb.read_text())["cells"]):
        if c.get("cell_type") == "code" and marker in "".join(c.get("source", [])) and any(
                "image/png" in o.get("data", {}) for o in c.get("outputs", [])):
            return i
    return None


def figure_list(res: Path) -> list[tuple[str, str]]:
    """(caption, path relative to results/) of the figures shown on the page, if present."""
    fig = res / "figures"
    out = []
    want = [  # (caption, notebook, text in the cell that draws it, which images of that cell)
        ("Scene, ground truth and classification maps (stage 00)", "00_baseline_training", "Individual PNG paths", None),
        ("Confusion matrices (stage 00)", "00_baseline_training", "Side-by-side confusion matrices", [2]),
        ("Calibration metrics (stage 00)", "00_baseline_training", "Side-by-side confusion matrices", [1]),
    ]
    for cap, stem, marker, which in want:
        i = _cell_with(res / "executed_notebooks" / f"{stem}.ipynb", marker)
        if i is None:
            continue
        imgs = sorted((fig / "notebooks" / stem).glob(f"cell{i:02d}_*.png"),
                      key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if which is None and len(imgs) > 1:
            imgs = imgs[:-1]          # last image of that cell is a thumbnail strip of the others
        elif which is not None:
            imgs = [p for p in imgs if int(p.stem.rsplit("_", 1)[1]) in which]
        out += [(cap, p.relative_to(res).as_posix()) for p in imgs]
    for pat, cap in (("Split_{}_3.png", "Split CP: predictions with the 95 % uncertainty mask (grey = set has more than one class)"),
                     ("SACP_{}_3.png", "SACP (window 5×5): predictions with the 95 % uncertainty mask"),
                     ("DAPM_{}_1.png", "DAPM: certain vs uncertain pixels (flip rate > 0.05)")):
        found = []
        for key, short in MODELS:
            folder = "conformal_reports_SACP_ws5_all_models" if pat.startswith("SACP") else "*"
            hit = sorted((fig / "reports").glob(f"{folder}/{pat.format(short)}")) if (fig / "reports").exists() else []
            if hit:
                found.append((short, hit[0]))
        if found:
            label = f"{cap} — left to right: {', '.join(s for s, _ in found)}"
            out += [(label, p.relative_to(res).as_posix()) for _, p in found]
    for pat, cap in (("{}_CreDE_spatial_maps.png", "CreDE uncertainty maps (TU / AU / EU)"),
                     ("{}_CREDIT_spatial_maps.png", "CREDIT uncertainty maps"),
                     ("{}_MultiHead_RAPS_prediction_map.png", "Multi-CP (RAPS) prediction map, uncertain pixels marked")):
        found = [(short, sorted(fig.rglob(pat.format(key)))) for key, short in MODELS]
        found = [(short, hit[0]) for short, hit in found if hit]
        if found:
            label = f"{cap} — left to right: {', '.join(s for s, _ in found)}"
            out += [(label, p.relative_to(res).as_posix()) for _, p in found]
    return out


# ---------------------------------------------------------------- page
def build(suite: str) -> dict | None:
    meta = META.get(suite)
    res = ROOT / "examples" / suite / "results"
    if not meta or not (res / "run_status.json").exists():
        return None
    status = json.loads((res / "run_status.json").read_text())
    ok = sum(s.get("ok", False) for s in status["stages"])
    minutes = sum(s.get("minutes") or 0 for s in status["stages"])

    cls_md, cls = classification(res)
    cp_md, cp = conformal(res)
    sacp_md, sacp_d = sacp(res)
    mcp_md, mcp = multicp(res)
    cred_md, cred = credal(res)
    dapm_md, dapm_d = dapm(res)
    figs = figure_list(res)

    role = {"main": "**Main study**", "replication": "**Replication of the main study**",
            "example": "Example implementation"}[meta["role"]]
    H, W = meta["scene"]
    kernels = ", ".join(f"[`{k}`](https://www.kaggle.com/code/{k})" for k in meta.get("kernels", [])) or "see provenance"

    def page(img_prefix: str, nb_prefix: str, site: bool) -> str:
        parts = [f"# {meta['name']}\n",
                 f"{role} · {meta['kind']} · {H}×{W} pixels · {meta['bands']} bands · {meta['classes']} classes · "
                 f"{meta['labelled']:,} labelled pixels\n"]
        if meta.get("source"):
            parts.append(f"Data source: {meta['source']}\n")
        parts.append(
            f"Run `{meta['run']}`: **{ok}/{len(status['stages'])} pipeline stages completed**, {minutes / 60:.1f} h of "
            f"Kaggle compute. Kernels: {kernels}.  \n"
            f"Trained models and full reports: [Hugging Face]({HF}/tree/main/{suite}).\n")
        si = split_info(res)
        if si:
            parts.append(f"Leakage-free spatial block split (identical for every model and every stage): `{si}`\n")
        for title, md in (("Classification (baseline models)", cls_md), ("Conformal prediction", cp_md),
                          ("Spatially-aware conformal prediction (SACP)", sacp_md),
                          ("Multi-head conformal prediction (Multi-CP, Bonferroni joint set)", mcp_md),
                          ("Credal methods (CreDE, CREDIT)", cred_md), ("DAPM (diffusion)", dapm_md)):
            if md:
                parts.append(f"## {title}\n\n{md}\n")
        if any("_ens_" in r.get("model", "") for r in rows(res, "classification_summary.csv")):
            parts.append(note("Note on two result files",
                         "In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and "
                         "`<backbone>_classification_report.json` over the baseline files of the same name, so those "
                         "files describe ensemble members, not the baseline models. The baseline numbers above are "
                         "taken from the output of `00_baseline_training.ipynb`. Later stages load the baseline "
                         "*model files*, which were not overwritten, so no uncertainty result is affected.", site))
        if figs:
            parts.append("## Figures\n")
            groups: dict[str, list[str]] = {}
            for cap, rel in figs:
                groups.setdefault(cap, []).append(rel)
            for cap, rels in groups.items():
                width = {1: 70, 2: 48}.get(len(rels), 32)
                imgs = "\n".join(f'<img src="{img_prefix}{r}" alt="{cap}" width="{width}%">' for r in rels)
                parts.append(f"**{cap}**\n\n<p>\n{imgs}\n</p>\n")
        parts.append("## Executed notebooks\n\nThe notebooks exactly as they ran on Kaggle, with every cell output:\n")
        for nb in sorted((res / "executed_notebooks").glob("*.ipynb")):
            parts.append(f"* [`{nb.name}`]({nb_prefix}executed_notebooks/{nb.name})")
        parts.append(f"\nEvery result file is listed with its SHA-256 in [`MANIFEST.json`]({nb_prefix}MANIFEST.json).\n")
        return "\n".join(parts)

    (ROOT / "examples" / suite / "README.md").write_text(page("results/", "results/", False))
    docs = ROOT / "docs" / "datasets"
    docs.mkdir(parents=True, exist_ok=True)
    gh_res = f"{GH}/blob/main/examples/{suite}/results/"
    (docs / f"{meta['slug']}.md").write_text(page(f"../../assets/{meta['slug']}/", gh_res, True))
    summary = {"suite": suite, **{k: meta[k] for k in ("slug", "name", "role", "bands", "classes", "labelled", "run")},
               "scene": meta["scene"], "stages_ok": ok, "stages": len(status["stages"]), "hours": round(minutes / 60, 1),
               "classification": cls, "conformal": cp, "sacp": sacp_d, "multicp": mcp, "credal": cred, "dapm": dapm_d,
               "figures": [rel for _, rel in figs]}
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / f"{meta['slug']}.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


def benchmark() -> None:
    """docs/benchmark.md from every docs/results/<slug>.json; placeholder pages for unpublished datasets."""
    res_dir = ROOT / "docs" / "results"
    done = {json.loads(p.read_text())["slug"]: json.loads(p.read_text()) for p in sorted(res_dir.glob("*.json"))}
    order = sorted((m for k, m in META.items() if not k.startswith("_")),
                   key=lambda m: ({"main": 0, "replication": 1}.get(m["role"], 2), m["name"]))
    acc_rows, cp_rows = [], []
    for m in order:
        link = f"[{m['name']}](datasets/{m['slug']}.md)"
        d = done.get(m["slug"])
        if not d:
            acc_rows.append([link, f"{m['scene'][0]}×{m['scene'][1]}", str(m["bands"]), str(m["classes"]), "publishing…", "", ""])
            page = ROOT / "docs" / "datasets" / f"{m['slug']}.md"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(f"# {m['name']}\n\n!!! info \"Being published\"\n    The results of run `{m['run']}` are "
                            "being moved to this repository and to Hugging Face. This page fills in automatically.\n")
            continue
        c = d["classification"]
        acc_rows.append([link, f"{m['scene'][0]}×{m['scene'][1]}", str(m["bands"]), str(m["classes"])]
                        + [f3(c.get(s, {}).get("accuracy")) for s in ("AlexNet", "GFNet", "ViT")])
        for label in ("Split CP", "RAPS", "Class-conditional CP"):
            v = d["conformal"].get(label, {})
            cp_rows.append([link, label] + [f"{f3(v.get(s, {}).get('coverage'))} / {f2(v.get(s, {}).get('set_size'))}"
                                            for s in ("AlexNet", "GFNet", "ViT")])
    md = ["# Results across datasets\n",
          "All numbers are read from the result tables of each run (no manual editing). "
          "Held-out **evaluation** pixels only; target coverage 0.95.\n",
          "## Classification accuracy (baseline models)\n",
          table(["Dataset", "Scene", "Bands", "Classes", "AlexNet", "GFNet", "ViT"], acc_rows), "",
          "## Conformal prediction: empirical coverage / average set size\n",
          table(["Dataset", "Method", "AlexNet", "GFNet", "ViT"], cp_rows) if cp_rows else "_No dataset published yet._",
          "\n!!! note \"Reading coverage\"\n    The guarantee P(y ∈ set) ≥ 0.95 assumes calibration and evaluation pixels are "
          "exchangeable. Under the spatial block split they come from different blocks, so a small shortfall below 0.95 "
          "on a scene with strong spatial structure is a genuine finding, not a bug.\n"]
    (ROOT / "docs" / "benchmark.md").write_text("\n".join(md))


def main() -> None:
    suites = sys.argv[1:] or sorted(META)
    for s in suites:
        if s.startswith("_"):
            continue
        r = build(s)
        print(f"{s}: {'built' if r else 'skipped (no results yet)'}")
    benchmark()


if __name__ == "__main__":
    main()
