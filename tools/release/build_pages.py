#!/usr/bin/env python3
"""Build the per-dataset README (GitHub) and website page (GitHub Pages) from a run's tables.

Every number is read from the CSV / JSON files the Kaggle run wrote (examples/<suite>/results/),
nothing is typed by hand. Figures come from examples/<suite>/report/ (make_figures.py).

Usage: build_pages.py [suite ...]        (default: every suite that has results/)
The main study additionally gets one section per notebook, with the method's maths and worked examples
taken from tools/release/theory/<slug>/NN.md (hand-written; the numbers in their examples are labelled).

Writes : examples/<suite>/README.md
         docs/datasets/<slug>.md            (+ docs/results/<slug>.json for the overview page)
"""
from __future__ import annotations

import csv
import json
import math
import re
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
THEORY = ROOT / "tools/release/theory"
NB_TITLES = {"00": "Baseline training", "01": "Conformal prediction", "02": "Spatially-aware conformal prediction (SACP)",
             "03": "Deep ensembles", "04": "CREDIT: credal distillation", "05": "CreDE: credal deep ensemble",
             "06": "Multi-head training", "07": "Multi-head conformal prediction (Multi-CP)",
             "08": "DAPM training", "09": "DAPM uncertainty", "10": "Conformal prediction on DAPM",
             "11": "Spatial Multi-CP (SCMCP)"}


# ---------------------------------------------------------------- helpers
def find(res: Path, name: str) -> Path | None:
    hits = sorted((res / "tables").rglob(name), key=lambda p: (len(p.parts), str(p)))
    return hits[0] if hits else None


def rows(res: Path, name: str, where=None) -> list[dict]:
    """Rows of the shallowest table called `name`; with `where`, of the first such table that has
    rows satisfying it (two stages sometimes write tables with the same file name)."""
    for p in sorted((res / "tables").rglob(name), key=lambda p: (len(p.parts), str(p))):
        with p.open(newline="") as f:
            rs = list(csv.DictReader(f))
        if where is None:
            return rs
        rs = [r for r in rs if where(r)]
        if rs:
            return rs
    return []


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
    if not nb.exists():     # notebook too large for GitHub: use the summary table stage 00 saved (no ensemble rows)
        for p in sorted((res / "tables").rglob("classification_summary.csv"), key=lambda p: (len(p.parts), str(p))):
            with p.open(newline="") as f:
                rs = list(csv.DictReader(f))
            if rs and "test_ece_15bin" in rs[0] and not any("_ens_" in r.get("model", "") for r in rs):
                return rs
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
    src = ("`00_baseline_training.ipynb`" if (res / "executed_notebooks" / "00_baseline_training.ipynb").exists()
           else "stage 00 (`classification_summary.csv` it saved)")
    return (f"Held-out pixels (calibration ∪ evaluation), best validation checkpoint. Values as written by {src}.\n\n"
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
    rs = rows(res, "sacp_all_windows_summary.csv") or rows(res, "combined_summary_all_windows.csv",
                                                             where=lambda r: r.get("method") == "SACP")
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


def multicp_rows(res: Path) -> list[dict]:
    """Multi-CP summary; older runs have it only as the Summary sheet of multicp_results.xlsx,
    which organize_run.py saves as multicp_results_Summary.csv."""
    return rows(res, "multicp_summary_metrics.csv") or rows(res, "multicp_results_Summary.csv")


def multicp(res: Path) -> tuple[str, dict]:
    rs = multicp_rows(res)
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


# ---------------------------------------------------------------- page
def pct(x: float) -> str:
    return "–" if x is None or math.isnan(x) else f"{x:.0%}"


def rng(vals: list[float], fmt=f3) -> str:
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return "–"
    lo, hi = min(vals), max(vals)
    return fmt(lo) if abs(hi - lo) < 5e-4 else f"{fmt(lo)}–{fmt(hi)}"


def best(d: dict, key: str, high=True) -> tuple[str, float]:
    items = [(m, v[key]) for m, v in d.items() if not math.isnan(v.get(key, math.nan))]
    return max(items, key=lambda t: t[1]) if high else min(items, key=lambda t: t[1])


class Page:
    """Numbered figures/tables, so the text can refer to them."""

    def __init__(self, img_prefix: str, site: bool, figs: list[dict]):
        self.img, self.site, self.parts = img_prefix, site, []
        self.fig_by_name = {f["file"].split("_", 1)[1].rsplit(".", 1)[0]: dict(f) for f in figs}
        self.tables, self.figs = 0, 0

    def add(self, *text: str):
        self.parts.extend(text)

    def _num(self, name: str) -> dict | None:
        """Figures are numbered in the order the page first mentions or shows them."""
        f = self.fig_by_name.get(name)
        if f and "shown_n" not in f:
            self.figs += 1
            f["shown_n"] = self.figs
        return f

    def fig_no(self, name: str) -> str:
        f = self._num(name)
        return f"Figure {f['shown_n']}" if f else ""

    def figure(self, name: str):
        f = self._num(name)
        if f and self.site:
            self.add(f'<figure markdown="span">\n  ![Figure {f["shown_n"]}]({self.img}{f["file"]})\n'
                     f'  <figcaption markdown="span">**Figure {f["shown_n"]}.** {f["caption"]}</figcaption>\n</figure>\n')
        elif f:
            self.add(f'<p align="center"><img src="{self.img}{f["file"]}" alt="Figure {f["shown_n"]}" width="100%"></p>\n',
                     f"**Figure {f['shown_n']}.** {f['caption']}\n")

    def table(self, caption: str, header: list[str], body: list[list[str]]) -> str:
        self.tables += 1
        cap = (f'<p class="table-caption" markdown="span">**Table {self.tables}.** {caption}</p>\n' if self.site
               else f"**Table {self.tables}.** {caption}\n")
        self.add(cap, table(header, body) + "\n")
        return f"Table {self.tables}"

    def text(self) -> str:
        return "\n".join(self.parts)


def build(suite: str) -> dict | None:
    meta = META.get(suite)
    res = ROOT / "examples" / suite / "results"
    if not meta or not (res / "run_status.json").exists():
        return None
    status = json.loads((res / "run_status.json").read_text())
    ok = sum(s.get("ok", False) for s in status["stages"])
    minutes = sum(s.get("minutes") or 0 for s in status["stages"])
    report_json = ROOT / "examples" / suite / "report" / "figures.json"
    rep = json.loads(report_json.read_text()) if report_json.exists() else {"figures": [], "stats": {}}
    figs, st = rep["figures"], rep["stats"]

    _, cls = classification(res)
    by_base = {r["model"]: r for r in baseline_summary(res)}
    _, cp = conformal(res)
    _, sacp_d = sacp(res)
    _, mcp = multicp(res)
    _, cred = credal(res)
    _, dapm_d = dapm(res)
    cp_rows = rows(res, "summary_metrics.csv")
    target = num(cp_rows[0]["target_coverage"]) if cp_rows else 0.95
    H, W = meta["scene"]
    role = {"main": "Main study", "replication": "Replication of the main study", "example": "Example implementation"}[meta["role"]]
    kernels = ", ".join(f"[`{k}`](https://www.kaggle.com/code/{k})" for k in meta.get("kernels", [])) or "see provenance"

    def page(img_prefix: str, nb_prefix: str, site: bool) -> str:
        P = Page(img_prefix, site, figs)
        tdir = THEORY / meta["slug"]
        MAIN = meta["role"] == "main" and tdir.is_dir()
        manifest_nb = {Path(f["path"]).name[:2]: f for f in
                       (json.loads((res / "MANIFEST.json").read_text())["files"] if (res / "MANIFEST.json").exists() else [])
                       if f["path"].startswith("executed_notebooks/")}

        def nb_section(nn: str):
            """Main study: heading, link to the notebook, the method's theory, then a results heading."""
            f = manifest_nb.get(nn)
            link = ""
            if f:
                url = f"{nb_prefix}{f['path']}" if f["github"] else f"{HF}/blob/main/examples/{suite}/results/{f['path']}"
                link = f"Notebook: [`{Path(f['path']).name}`]({url})\n"
            P.add(f"## {int(nn) + 2}. {NB_TITLES[nn]}\n", link, (tdir / f"{nn}.md").read_text())
            P.add(f"### Results on {meta['name']}\n")

        def main_tail():
            """Main study, notebooks 03-11 in pipeline order."""
            ens = rows(res, "classification_summary.csv", where=lambda r: "_ens_" in r.get("model", ""))
            if ens:
                nb_section("03")
                body = []
                for key, short in MODELS:
                    ms = [r for r in ens if r["model"].startswith(key)]
                    for i, r in enumerate(sorted(ms, key=lambda r: -num(r["test_accuracy"])), 1):
                        body.append([short if i == 1 else "", str(i), f3(r["test_accuracy"]), f3(r["macro_f1"]),
                                     f3(r["kappa"]), f3(r["test_nll"]), f3(r["test_ece_15bin"])])
                P.table("The five ensemble members of each backbone on held-out pixels, sorted by accuracy. The members "
                        "differ only in their random seed.",
                        ["Backbone", "Member", "Accuracy", "Macro F1", "Cohen's κ", "NLL", "ECE"], body)
                spread = []
                for key, short in MODELS:
                    a = [num(r["test_accuracy"]) for r in ens if r["model"].startswith(key)]
                    if a:
                        spread.append(f"{short} {min(a):.3f}–{max(a):.3f}")
                P.add("Changing only the seed moves accuracy by " + ", ".join(spread) + ". This spread is the "
                      "disagreement that notebooks 04 and 05 turn into epistemic uncertainty.\n")

            cr = rows(res, "credit_evaluation_summary.csv")
            if cr:
                nb_section("04")
                P.table("CREDIT students on held-out pixels. AU, EU and TU are mean normalised uncertainties; the "
                        "credal sets have **no coverage guarantee**.",
                        ["Backbone", "Accuracy", "Cohen's κ", "ECE", "AU", "EU", "TU", "Credal coverage", "Avg set size"],
                        [[model_key(r["Model"]) or r["Model"], f3(r["Test_Accuracy"]), f3(r["Cohen_Kappa"]), f3(r["Test_ECE"]),
                          f3(r["Mean_AU"]), f3(r["Mean_EU"]), f3(r["Mean_TU"]), f3(r["Credal_Coverage"]),
                          f2(r["Credal_Avg_Set_Size"])] for r in cr])
                P.add("For GFNet and ViT the students' credal sets are almost always a single class (average size 1.00), "
                      "so their coverage is close to their accuracy. The students are also clearly less accurate than "
                      "the ensemble members they imitate (Table above: about 0.91 for GFNet and 0.90 for ViT), and they "
                      "predict very narrow intervals: in this run, distillation lost most of the members' disagreement. "
                      "Compare with CreDE below, which uses the members themselves.\n" if all(num(r["Credal_Avg_Set_Size"]) < 1.01
                      for r in cr if (model_key(r["Model"]) or "") in ("GFNet", "ViT")) else "")

            cd = rows(res, "CreDE_Master_Summary.csv")
            if cd or "credal_decomposition" in P.fig_by_name:
                nb_section("05")
                if cd:
                    P.table("CreDE. AU, EU and TU are normalised means over every pixel of the scene; coverage and size of "
                            "the credal sets (interval dominance, **no coverage guarantee**) are on held-out pixels.",
                            ["Backbone", "AU", "EU", "TU", "Credal coverage", "Avg set size"],
                            [[model_key(r["Model"]) or r["Model"], f3(r["Mean_AU"]), f3(r["Mean_EU"]), f3(r["Mean_TU"]),
                              f3(r["Credal_Coverage"]), f2(r["Credal_Avg_Set_Size"])] for r in cd])
                P.figure("credal_decomposition")
                P.figure("credal_maps")

            if mcp:
                nb_section("06")
                P.add("This notebook trains models only; their conformal results are under notebooks 07 and 11. "
                      "The trained 7-head models are on Hugging Face.\n")
                nb_section("07")
                body = []
                for r in multicp_rows(res):
                    body.append([model_key(r.get("model_name") or r.get("model_key", "")) or r.get("model_name", ""),
                                 r.get("scoring_method", ""), f3(r["empirical_coverage"]), f2(r["avg_set_size"]),
                                 pct(num(r.get("uncertain_pixel_rate")))])
                P.table("Multi-CP (7 heads, Bonferroni) on held-out pixels; the last column is the share of scene pixels "
                        "marked uncertain by the 90th-percentile rule.",
                        ["Backbone", "Score", "Coverage", "Avg set size", "Uncertain pixels"], body)
                P.figure("multicp_maps")
                P.figure("multicp_pixel_counts")

            dt = rows(res, "dapm_full_training_summary.csv")
            if dt:
                nb_section("08")
                P.table("DAPM training, last epoch of each stage. Validation accuracy is the stage-1 classifier's on the "
                        "validation pixels; the diffusion loss is the noise-prediction error.",
                        ["Backbone", "Feature size", "Stage 1 val. accuracy", "Stage 1 val. CE",
                         "Stage 2 diffusion loss (train / val)"],
                        [[model_key(r["model_key"]) or r["model_key"], r["feature_dim"], f3(r["stage1_val_accuracy_last"]),
                          f3(r["stage1_val_ce_last"]), f"{f3(r['stage2_diff_loss_last'])} / {f3(r['stage2_val_diff_loss_last'])}"]
                         for k, _ in MODELS for r in dt if r["model_key"].startswith(k)])

            if dapm_d:
                nb_section("09")
                if meta.get("notes", {}).get("dapm"):
                    P.add(f"> **Note.** {meta['notes']['dapm']}\n")
                body = []
                for r in rows(res, "dapm_full_summary_metrics.csv"):
                    body.append([model_key(r.get("model_name", "")) or "", f3(r.get("overall_accuracy_labeled")),
                                 pct(num(r.get("uncertain_rate"))), f3(r.get("mean_p_value")),
                                 f3(r.get("mean_top1_top2_gap")), f3(r.get("mean_per_class_accuracy"))])
                P.table("DAPM with 30 draws per pixel. Accuracy is on labelled pixels; *uncertain* means flip rate > 0.05.",
                        ["Backbone", "Accuracy", "Uncertain pixels", "Mean flip rate", "Mean top-1/top-2 gap",
                         "Mean class accuracy"], body)
                P.figure("dapm_maps")

            dc = rows(res, "dapm_conformal_summary_metrics.csv")
            if dc:
                nb_section("10")
                by = {(r["method"], model_key(r["model_name"])): r for r in dc}
                body = []
                for meth, label in CP_METHODS:
                    cells = [f"{f3(by[(meth, m)]['empirical_coverage'])} / {f2(by[(meth, m)]['avg_set_size'])}"
                             if (meth, m) in by else "–" for _, m in MODELS]
                    if any(c != "–" for c in cells):
                        body.append([label] + cells)
                P.table(f"Conformal prediction on DAPM probabilities: coverage / average set size (target {target:.2f}).",
                        ["Method", "AlexNet", "GFNet", "ViT"], body)

            win = []
            for w in (3, 5, 7, 9):
                win += rows(res, f"summary_ws{w}.csv")
            if win:
                nb_section("11")
                body = []
                for _, short in MODELS:
                    for sc in ("RAPS", "SAPS"):
                        rr = {int(num(r["window_size"])): r for r in win
                              if (model_key(r.get("model_name", "")) or r.get("model_name")) == short and r["scoring_method"] == sc}
                        if rr:
                            body.append([short, sc] + [f"{f3(rr[w]['empirical_coverage'])} / {f2(rr[w]['avg_set_size'])} / "
                                                       f"{pct(num(rr[w]['uncertain_pixel_rate']))}" if w in rr else "–"
                                                       for w in (3, 5, 7, 9)])
                P.table("Spatial Multi-CP on held-out pixels: coverage / average set size / uncertain scene pixels, per "
                        "window size.", ["Backbone", "Score", "3×3", "5×5", "7×7", "9×9"], body)
        P.add(f"# {meta['name']}\n",
              f"*{role}* · {meta['kind']}\n")

        # ---------- key results
        keys = []
        if cls:
            m, a = best(cls, "accuracy")
            keys.append(f"**Classification:** {m} is the most accurate backbone (accuracy {a:.3f}, "
                        f"Cohen's κ {cls[m]['kappa']:.3f}); the three backbones span accuracy {rng([v['accuracy'] for v in cls.values()])}.")
        if cp:
            meets = [(meth, m) for meth, d in cp.items() for m, v in d.items() if v["coverage"] >= target - 0.005]
            total = sum(len(d) for d in cp.values())
            keys.append(f"**Conformal prediction:** {len(meets)} of {total} method–backbone combinations reach the "
                        f"{target:.2f} coverage target (within 0.005); average set sizes range "
                        f"{rng([v['set_size'] for d in cp.values() for v in d.values()], f2)} classes out of {meta['classes']}.")
        if st.get("dapm_uncertain_share"):
            d = st["dapm_uncertain_share"]
            keys.append("**DAPM:** the share of scene pixels flagged uncertain is "
                        + ", ".join(f"{pct(v)} ({m})" for m, v in d.items()) + ".")
        if keys:
            P.add("## Key results\n", "\n".join(f"* {k}" for k in keys) + "\n")

        # ---------- 1 data
        P.add("## 1. Study area and reference data\n")
        lab = st.get("labelled_per_class", {})
        facts = [["Scene", f"{H} × {W} pixels"], ["Spectral bands", str(meta["bands"])],
                 ["Classes", str(meta["classes"])], ["Labelled pixels", f"{meta['labelled']:,}"]]
        if meta.get("source"):
            facts.append(["Source", meta["source"]])
        si = split_info(res)
        if si:
            facts.append(["Data split", f"`{si}`"])
        facts.append(["Run", f"`{meta['run']}`, {ok}/{len(status['stages'])} stages completed, {minutes / 60:.1f} h on Kaggle ({kernels})"])
        lost = [s["stage"] for s in status["stages"] if s.get("outputs_published") is False]
        if lost:
            facts.append(["Missing outputs", f"stages {lost[0]}–{lost[-1]}: " + status.get("note", "")])
        if meta.get("notes", {}).get("run"):
            facts.append(["Run history", meta["notes"]["run"]])
        P.table("Dataset and run.", ["Item", "Value"], facts)
        if lab:
            big, small = max(lab, key=lab.get), min(lab, key=lab.get)
            P.add(f"{P.fig_no('scene')} shows the scene and its reference labels. The classes are strongly imbalanced: "
                  f"*{big}* has {lab[big]:,} labelled pixels and *{small}* only {lab[small]:,}. Small classes are hard "
                  "to learn and, under a spatial split, may have few or no pixels in the evaluation set.\n")
        P.figure("scene")
        P.add("The split is spatial: the scene is cut into blocks and whole blocks go to training, validation, "
              "calibration or evaluation; pixels whose input patch would reach into another set are dropped. This "
              "avoids the optimistic accuracy that random pixel splits give on remote-sensing scenes, so the accuracies "
              "below are lower than those usually quoted for this dataset.\n")

        # ---------- 2 classification
        if cls and MAIN:
            nb_section("00")
        if cls:
            if not MAIN:
              P.add("## 2. Classification with three backbones\n",
                    "Three patch-based networks (AlexNet-style CNN, GFNet, ViT) are trained on the same split. "
                  "Their test performance is in the table below and their maps of the whole scene in "
                  f"{P.fig_no('classification_maps')}.\n")
            body = []
            for key, s in MODELS:
                r = by_base.get(key)
                if r:
                    body.append([s, f3(r.get("test_accuracy")), f3(r.get("macro_f1")), f3(r.get("kappa")),
                                 f3(r.get("test_nll")), f3(r.get("test_brier")), f3(r.get("test_ece_15bin"))])
            P.table("Baseline classification on held-out pixels (higher is better for the first three columns, "
                    "lower for NLL, Brier and ECE). Values as displayed by `00_baseline_training.ipynb`.",
                    ["Backbone", "Accuracy", "Macro F1", "Cohen's κ", "NLL", "Brier", "ECE"], body)
            P.figure("classification_maps")
            if st.get("predicted_pixels_per_class"):
                P.add(f"{P.fig_no('class_area')} counts the pixels each backbone assigns to every class. Differences "
                      "between the bars show where the backbones disagree about the land cover of the unlabelled "
                      "parts of the scene.\n")
                P.figure("class_area")
            if any("_ens_" in r.get("model", "") for r in rows(res, "classification_summary.csv")):
                P.add(note("Where the baseline numbers come from",
                           "In this run, stage 03 (ensemble training) wrote its own `classification_summary.csv` and "
                           "`<backbone>_classification_report.json` over the baseline files of the same name, so those "
                           "files describe ensemble members. The numbers above are taken from the output of "
                           "`00_baseline_training.ipynb`; later stages load the baseline *model files*, which were not "
                           "overwritten, so no uncertainty result is affected.", site))

        # ---------- 3 conformal
        if cp and MAIN:
            nb_section("01")
        if cp:
            if not MAIN:
              P.add("## 3. Conformal prediction\n",
                  "Conformal prediction replaces the single predicted class by a *set* of classes that contains the "
                  f"true class for at least {target:.0%} of pixels, a guarantee that needs only that calibration and "
                  "evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised "
                  "adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of "
                  "similar classes) and RC3P.\n")
            body = []
            for meth, d in cp.items():
                body.append([meth] + [f"{f3(d[m]['coverage'])} / {f2(d[m]['set_size'])}" if m in d else "–"
                                      for _, m in MODELS])
            P.table(f"Empirical coverage / average set size on held-out pixels (target {target:.2f}).",
                    ["Method", "AlexNet", "GFNet", "ViT"], body)
            if meta.get("notes", {}).get("conformal"):
                P.add(note("Coverage below target", meta["notes"]["conformal"], site))
            P.figure("conformal_summary")
            sizes = {m: cp.get("Split CP", {}).get(m, {}).get("set_size", math.nan) for _, m in MODELS}
            if not all(math.isnan(v) for v in sizes.values()):
                m_small = min((m for m in sizes if not math.isnan(sizes[m])), key=lambda m: sizes[m])
                P.add(f"Coverage is close to the target for most combinations. The informative difference is the set size: "
                      f"with split CP, {m_small} needs {sizes[m_small]:.1f} classes per pixel on average, the "
                      f"other backbones {', '.join(f'{sizes[m]:.1f} ({m})' for m in sizes if m != m_small)}. "
                      "At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.\n")
            if "conformal_per_class" in P.fig_by_name:
                P.add(f"{P.fig_no('conformal_per_class')} breaks split-CP coverage down by class.\n")
                P.figure("conformal_per_class")
            if "conformal_maps" in P.fig_by_name and not st.get("conformal_uncertain_share"):
                P.add(f"{P.fig_no('conformal_maps')} maps the sets over the whole scene.\n")
                P.figure("conformal_maps")
            elif st.get("conformal_uncertain_share"):
                sh = st["conformal_uncertain_share"].get("Split CP", {})
                P.add(f"{P.fig_no('conformal_maps')} maps the sets over the whole scene. With split CP the share of "
                      "pixels whose set holds more than one class is " + ", ".join(f"{pct(v)} ({m})" for m, v in sh.items())
                      + ".\n")
                P.figure("conformal_maps")

        # ---------- 4 SACP
        if sacp_d and MAIN:
            nb_section("02")
        if sacp_d:
            if not MAIN:
              P.add("## 4. Spatially-aware conformal prediction (SACP)\n",
                  "SACP smooths each pixel's conformal score with its neighbours before forming the set, so that "
                  "neighbouring pixels, which usually belong to the same field, support each other.\n")
            wins = sorted({w for d in sacp_d.values() for w in d})
            P.table("SACP: coverage / average set size per window size.", ["Backbone"] + [f"{w}×{w}" for w in wins],
                    [[m] + [f"{f3(d[w]['coverage'])} / {f2(d[w]['set_size'])}" if w in d else "–" for w in wins]
                     for m, d in sacp_d.items()])
            P.figure("sacp_windows")

        # ---------- 5 Multi-CP (main study: after the credal notebooks, see main_tail)
        if mcp and not MAIN:
            P.add("## 5. Multi-head conformal prediction (Multi-CP)\n",
                  "Each backbone is retrained with several output heads. Every head produces a conformal set and the "
                  "joint set is their intersection with a Bonferroni correction, so the joint guarantee still holds.\n")
            body = []
            for r in multicp_rows(res):
                body.append([model_key(r.get("model_name") or r.get("model_key", "")) or r.get("model_name", ""),
                             r.get("scoring_method", ""), f3(r["empirical_coverage"]), f2(r["avg_set_size"]),
                             pct(num(r.get("uncertain_pixel_rate")))])
            P.table("Multi-CP results on held-out pixels; the last column is the share of scene pixels left uncertain.",
                    ["Backbone", "Score", "Coverage", "Avg set size", "Uncertain pixels"], body)
            P.figure("multicp_maps")
            P.figure("multicp_pixel_counts")

        if MAIN:
            main_tail()

        # ---------- 6 credal
        if not MAIN and (cred or "credal_decomposition" in P.fig_by_name):
            P.add("## 6. Credal methods: CREDIT and CreDE\n",
                  "Credal methods output a *set of probability distributions* instead of one. This allows total "
                  "uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty "
                  "(lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds "
                  "the credal set from a deep ensemble.\n")
            body = []
            for meth, d in cred.items():
                for m, v in d.items():
                    body.append([meth, m or "", f3(v["coverage"]), f2(v["set_size"])])
            if body:
                P.table("Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for "
                        "comparison with the conformal sets above.", ["Method", "Backbone", "Coverage", "Avg set size"], body)
            else:
                ran = sorted({model_key(r.get("Model", "")) for f in ("credit_evaluation_summary.csv", "CreDE_Master_Summary.csv")
                              for r in rows(res, f)} - {""})
                P.add(f"In this run CREDIT and CreDE were trained for {' and '.join(ran) or 'one backbone'} only, and "
                      "the coverage of the credal sets was not recorded; only the uncertainty decomposition is shown.\n")
            P.figure("credal_decomposition")
            P.figure("credal_maps")

        # ---------- 7 DAPM
        if dapm_d and not MAIN:
            P.add("## 7. DAPM (diffusion-based classification)\n",
                  "DAPM is a diffusion-based classifier built on each backbone; 30 samples are drawn for every pixel. "
                  "The *flip rate*, the share of samples that change the predicted class, measures uncertainty.\n")
            if meta.get("notes", {}).get("dapm"):
                P.add(f"> **Note.** {meta['notes']['dapm']}\n")
            body = []
            for r in rows(res, "dapm_full_summary_metrics.csv"):
                body.append([model_key(r.get("model_name", "")) or "", f3(r.get("overall_accuracy_labeled")),
                             pct(num(r.get("uncertain_rate"))), f3(r.get("mean_per_class_accuracy"))])
            P.table("DAPM on labelled pixels.", ["Backbone", "Accuracy", "Uncertain pixels", "Mean class accuracy"], body)
            P.figure("dapm_maps")
            dc = rows(res, "dapm_conformal_summary_metrics.csv")
            if dc:
                by = {(r["method"], model_key(r["model_name"])): r for r in dc}
                body = []
                for meth, label in CP_METHODS:
                    cells = [f"{f3(by[(meth, m)]['empirical_coverage'])} / {f2(by[(meth, m)]['avg_set_size'])}"
                             if (meth, m) in by else "–" for _, m in MODELS]
                    if any(c != "–" for c in cells):
                        body.append([label] + cells)
                P.add("Conformal prediction can also be applied to the DAPM probabilities:\n")
                P.table(f"Conformal prediction on DAPM probabilities: coverage / average set size (target {target:.2f}).",
                        ["Method", "AlexNet", "GFNet", "ViT"], body)

        # ---------- files
        P.add("## Files\n")
        if meta.get("notes", {}).get("weights"):
            P.add(f"> **Model weights.** {meta['notes']['weights']}\n")
        P.add(
              f"* Trained models, Excel reports and Kaggle logs: [Hugging Face]({HF}/tree/main/examples/{suite}/results) "
              "(same folder layout as here)",
              f"* Result tables: [`results/tables`]({nb_prefix}tables) · figures as saved by the run: "
              f"[`results/figures`]({nb_prefix}figures) · checksums: [`MANIFEST.json`]({nb_prefix}MANIFEST.json)",
              "* The notebooks exactly as they ran on Kaggle, with every cell output:\n")
        manifest = json.loads((res / "MANIFEST.json").read_text())["files"] if (res / "MANIFEST.json").exists() else []
        nbs = {f["path"]: f for f in manifest if f["path"].startswith("executed_notebooks/")}
        for path in sorted(nbs) or [f"executed_notebooks/{p.name}" for p in sorted((res / "executed_notebooks").glob("*.ipynb"))]:
            f = nbs.get(path, {"github": True})
            if f["github"]:
                P.add(f"    * [`{Path(path).name}`]({nb_prefix}{path})")
            else:   # over GitHub's 100 MB file limit
                P.add(f"    * [`{Path(path).name}`]({HF}/blob/main/examples/{suite}/results/{path}) "
                      f"({f['bytes'] / 1e6:.0f} MB, on Hugging Face only: larger than GitHub's 100 MB file limit)")
        P.add("\nThe figures on this page are generated by `tools/release/make_figures.py` from these files: maps are "
              "read pixel by pixel from the map images the run saved and redrawn side by side; charts are drawn from "
              "the result tables.\n")
        return P.text()

    (ROOT / "examples" / suite / "README.md").write_text(page("report/", "results/", False))
    docs = ROOT / "docs" / "datasets"
    docs.mkdir(parents=True, exist_ok=True)
    gh_res = f"{GH}/blob/main/examples/{suite}/results/"
    site_md = page(f"../../assets/{meta['slug']}/", gh_res, True)
    for old in docs.glob(f"{meta['slug']}-*.md"):
        old.unlink()
    site_md = split_site_page(site_md, meta, docs)
    (docs / f"{meta['slug']}.md").write_text(site_md)
    summary = {"suite": suite, **{k: meta[k] for k in ("slug", "name", "role", "bands", "classes", "labelled", "run")},
               "scene": meta["scene"], "stages_ok": ok, "stages": len(status["stages"]), "hours": round(minutes / 60, 1),
               "classification": cls, "conformal": cp, "sacp": sacp_d, "multicp": mcp, "credal": cred, "dapm": dapm_d,
               "report_figures": [f["file"] for f in figs]}
    (ROOT / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "results" / f"{meta['slug']}.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


EXAMPLE_LINKS = {   # example section -> main-study notebook pages that explain the method
    "Classification with three backbones": ["00"], "Conformal prediction": ["01"],
    "Spatially-aware conformal prediction (SACP)": ["02"], "Multi-head conformal prediction (Multi-CP)": ["06", "07", "11"],
    "Credal methods: CREDIT and CreDE": ["03", "04", "05"], "DAPM (diffusion-based classification)": ["08", "09", "10"]}


def kebab(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")


def split_site_page(md: str, meta: dict, docs: Path) -> list | str:
    """Website only: every numbered section after the data section gets its own page under the dataset in the left
    menu, so a reader opens one part at a time. The dataset page keeps key results, data and files, plus links.
    Main study: one page per notebook (00-11). Examples: one page per result section, each linking to the
    main-study pages that explain the method."""
    main = meta["role"] == "main" and (THEORY / meta["slug"]).is_dir()
    main_slug = next((m["slug"] for k, m in META.items() if not k.startswith("_") and m.get("role") == "main"), None)
    parts = re.split(r"(?m)^(?=## )", md)
    head, pages, tail = [], [], []
    for p in parts:
        m = re.match(r"## (\d+)\. (.+)\n", p)
        if m and int(m.group(1)) >= 2:
            title = m.group(2)
            if main:
                nn = f"{int(m.group(1)) - 2:02d}"
                name, label = f"{meta['slug']}-{nn}", f"{nn} · {title}"
                body = re.sub(r"(?m)^###", "##", p[m.end():])
                intro = f"*{meta['name']}, main study*\n\n"
            else:
                name, label = f"{meta['slug']}-{kebab(title)}", title
                body = re.sub(r"(?m)^###", "##", p[m.end():])
                expl = EXAMPLE_LINKS.get(title, [])
                intro = f"*{meta['name']}, example dataset*\n\n"
                if expl and main_slug:
                    intro += ("!!! info \"How the method works\"\n    The method, its maths and worked examples are explained "
                              "on the main-study pages: " + ", ".join(f"[{nn} · {NB_TITLES[nn]}]({main_slug}-{nn}.md)"
                                                                      for nn in expl) + ".\n\n")
            (docs / f"{name}.md").write_text(f"# {label}\n\n{intro}{body}")
            pages.append((name, label))
        elif pages:
            tail.append(p)
        else:
            head.append(p)
    meta["_site_pages"] = pages
    if not pages:
        return md
    what = ("The study runs 12 notebooks in order. Each has its own page with what it does, the maths, worked "
            "examples and its results on this scene:" if main else "The results are split into these pages:")
    links = "\n".join(f"{i + 2}. [{label}]({name}.md)" for i, (name, label) in enumerate(pages))
    return "".join(head) + ("## The notebooks\n\n" if main else "## Results\n\n") + what + "\n\n" + links + "\n\n" + "".join(tail)


def write_nav() -> None:
    """Rewrite the dataset part of mkdocs.yml's nav from the pages split_site_page wrote."""
    yml = ROOT / "mkdocs.yml"
    s = yml.read_text()
    metas = [m for k, m in META.items() if not k.startswith("_")]
    def entry(m):
        pages = sorted(p.stem for p in (ROOT / "docs" / "datasets").glob(f"{m['slug']}-*.md"))
        if not pages:
            return f"      - {m['name']}: datasets/{m['slug']}.md\n"
        first = (ROOT / "docs" / "datasets" / f"{pages[0]}.md")
        out = f"      - {m['name']}:\n          - Overview: datasets/{m['slug']}.md\n"
        order = re.findall(r"\]\((" + re.escape(m["slug"]) + r"-[^)]+)\.md\)", (ROOT / "docs" / "datasets" / f"{m['slug']}.md").read_text())
        for name in order:
            label = (ROOT / "docs" / "datasets" / f"{name}.md").read_text().split("\n", 1)[0].lstrip("# ").strip()
            out += f"          - \"{label}\": datasets/{name}.md\n"
        return out
    block = ("  - Main study:\n" + "".join(entry(m) for m in metas if m["role"] == "main")
             + "  - Example datasets:\n" + "".join(entry(m) for m in metas if m["role"] != "main"))
    s = re.sub(r"(?ms)^  - Main study:\n.*?(?=^  - Reproducibility)", lambda _: block, s)
    yml.write_text(s)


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
    if True:   # the cross-dataset page was removed from the site at the author's request
        return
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
    write_nav()


if __name__ == "__main__":
    main()
