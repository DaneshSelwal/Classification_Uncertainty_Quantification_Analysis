#!/usr/bin/env python3
"""Curated report figures for one dataset, built from the run's own outputs.

Nothing is re-run. Maps are recovered pixel-exactly from the map images the run saved
(each image cell is sampled at its centre and snapped to the run's class palette; a map is used
only if >= 99 % of its cells match a palette colour), then redrawn side by side with one legend.
Bar and line charts are drawn from the run's CSV tables.

Usage : make_figures.py <suite> [...]
Writes: examples/<suite>/report/figNN_<name>.png and examples/<suite>/report/figures.json
        (figure list + the numbers computed from the recovered maps, used by build_pages.py)
"""
from __future__ import annotations

import colorsys
import csv
import json
import math
import sys
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[2]
META = json.loads((ROOT / "tools/release/datasets.json").read_text())

MODELS = [("AlexNet_CNN", "AlexNet"), ("GFNet", "GFNet"), ("ViT_UNet", "ViT")]
MODEL_COLOR = {"AlexNet": "#257de0", "GFNet": "#f47230", "ViT": "#00b894"}   # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
UNCERTAIN = "#808080"
BINARY = ["#FFFF00", "#001F3F"]        # certain / uncertain, as drawn by the run

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


# ------------------------------------------------------------------ palette (same as the notebooks)
BASE = ["#0000FF", "#00FF00", "#FF0000", "#00FFFF", "#FF00FF", "#FFFF00", "#A52A2A", "#FFA500", "#7FFF00", "#8A2BE2"]


def class_colors(n: int) -> list[str]:
    if n <= len(BASE):
        return BASE[:n]
    k = n - len(BASE)
    extra = []
    for i in range(k):
        r, g, b = colorsys.hsv_to_rgb((0.05 + i / max(k, 1)) % 1.0, 0.85, 0.95)
        extra.append("#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)))
    return BASE + extra


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def uncertain_color(cols: list[str]) -> str:
    g = rgb(UNCERTAIN)
    return "#2F2F2F" if any(math.dist(g, rgb(c)) < 60 for c in cols) else UNCERTAIN


# ------------------------------------------------------------------ map recovery
def panels(path: Path, fill: float = 0.97) -> list[tuple[int, int, int, int]]:
    """Exact pixel boxes (x0, y0, x1, y1) of the solid map panels of an image, row-major."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    f = max(1, min(a.shape[:2]) // 400)
    m = (a[::f, ::f] < 236).any(2)
    h, w = m.shape
    seen = np.zeros_like(m)
    boxes = []
    for y in range(h):
        for x in np.flatnonzero(m[y] & ~seen[y]):
            if seen[y, x]:
                continue
            q, ys, xs, n = deque([(y, x)]), [y], [x], 0
            seen[y, x] = True
            while q:
                cy, cx = q.popleft()
                n += 1
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
                        ys.append(ny)
                        xs.append(nx)
            y0, y1, x0, x1 = min(ys), max(ys) + 1, min(xs), max(xs) + 1
            if (y1 - y0) * f >= 60 and (x1 - x0) * f >= 60 and n / ((y1 - y0) * (x1 - x0)) >= fill:
                boxes.append((x0 * f, y0 * f, x1 * f, y1 * f))
    boxes.sort(key=lambda b: (round(b[1] / 50), b[0]))
    nonwhite = (a < 236).any(2)
    out = []
    for x0, y0, x1, y1 in boxes:
        X0, Y0 = max(0, x0 - 8), max(0, y0 - 8)
        sub = nonwhite[Y0:min(a.shape[0], y1 + 8), X0:min(a.shape[1], x1 + 8)]
        cols, rows = np.flatnonzero(sub.mean(0) > 0.6), np.flatnonzero(sub.mean(1) > 0.6)
        out.append((X0 + cols[0], Y0 + rows[0], X0 + cols[-1] + 1, Y0 + rows[-1] + 1))
    return out


def recover(path: Path | None, palette: list[str], H: int, W: int, panel: int = 0,
            box: tuple | None = None, quiet: bool = False, min_ok: float = 0.99) -> np.ndarray | None:
    """Index grid (H x W) into `palette`, or None if the image is missing or does not match the palette."""
    if path is None or not path.exists():
        return None
    a = np.asarray(Image.open(path).convert("RGB"))
    if box is None:
        if H == a.shape[0] and W == a.shape[1]:
            box = (0, 0, W, H)                       # already one image pixel per scene pixel
        else:
            ps = panels(path)
            if len(ps) <= panel:
                return None
            box = ps[panel]
    x0, y0, x1, y1 = box
    xs = (x0 + (np.arange(W) + 0.5) * (x1 - x0) / W).astype(int)
    ys = (y0 + (np.arange(H) + 0.5) * (y1 - y0) / H).astype(int)
    g = a[ys][:, xs].astype(np.int32)
    p = np.array([rgb(c) for c in palette], dtype=np.int32)
    d = ((g[..., None, :] - p) ** 2).sum(-1)
    ok = float((d.min(-1) <= 40 ** 2).mean())
    if ok >= 0.99:
        return d.argmin(-1)
    if (x1 - x0) / W >= 1.5 and (y1 - y0) / H >= 1.5:
        # the run saved the map with smoothing: cell centres on class boundaries are blends of two colours.
        # Use, in every cell's block of image pixels, the pixel closest to a palette colour.
        ye = np.linspace(y0, y1, H + 1).astype(int)
        xe = np.linspace(x0, x1, W + 1).astype(int)
        best = np.full((H, W), np.iinfo(np.int32).max)
        idx = np.zeros((H, W), dtype=np.int64)
        for dy in range(int(np.diff(ye).max())):
            yy = np.minimum(ye[:-1] + dy, ye[1:] - 1)
            for dx in range(int(np.diff(xe).max())):
                xx = np.minimum(xe[:-1] + dx, xe[1:] - 1)
                dd = ((a[yy][:, xx].astype(np.int32)[..., None, :] - p) ** 2).sum(-1)
                m, k = dd.min(-1), dd.argmin(-1)
                better = m < best
                best[better], idx[better] = m[better], k[better]
        ok2 = float((best <= 40 ** 2).mean())
        if ok2 >= min_ok:
            APPROX.append(path.name)
            return idx
        ok = max(ok, ok2)
    if not quiet:
        print(f"  ! {path.name}: only {ok:.1%} of cells match the palette, not used")
    return None


# ------------------------------------------------------------------ data helpers
def csv_rows(res: Path, name: str, where=None) -> list[dict]:
    """Rows of the first table called `name` (shallowest path first); with `where`, of the first one
    that has rows satisfying it (two stages sometimes write tables with the same file name)."""
    for hit in sorted((res / "tables").rglob(name), key=lambda p: (len(p.parts), str(p))):
        with hit.open(newline="") as f:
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


def short(name: str) -> str | None:
    n = (name or "").replace(" ", "_").lower()
    for key, s in MODELS:
        if n.startswith(key.lower()) or n == s.lower() or n.startswith(s.lower() + "_"):
            return s
    return "AlexNet" if n.startswith("alexnet") else "ViT" if n.startswith("vit") else None


def crop(path: Path | None, panel: int = 0) -> np.ndarray | None:
    """The map panel of a saved figure, cut out unchanged (fallback when the image is smaller than the
    scene, so the class of every pixel cannot be read back exactly). The map is the longest run of rows,
    and within it of columns, that are almost entirely non-white; title and colour bar are left out."""
    if path is None:
        return None
    a = np.asarray(Image.open(path).convert("RGB"))
    ink = (a < 235).any(-1)

    def runs(frac, thr):
        on = np.r_[False, frac > thr, False]
        edges = np.flatnonzero(on[1:] != on[:-1]).reshape(-1, 2)
        return [(b, e) for b, e in edges if e - b >= 50]

    boxes = []                                  # candidate panels, largest area = the map (not the colour bar)
    for x0, x1 in runs(ink.mean(0), 0.5):
        for y0, y1 in runs(ink[:, x0:x1].mean(1), 0.9):
            boxes.append(((y1 - y0) * (x1 - x0), y0, y1, x0, x1))
    if len(boxes) <= panel:
        return None
    boxes = sorted(boxes, reverse=True)[:panel + 1] if panel else boxes
    _, y0, y1, x0, x1 = max(boxes) if not panel else sorted(boxes, key=lambda b: b[3])[panel]
    return a[y0:y1, x0:x1]


def one(res: Path, pattern: str) -> Path | None:
    hits = sorted((res / "figures").rglob(pattern), key=lambda p: (len(p.parts), str(p)))
    return hits[0] if hits else None


# ------------------------------------------------------------------ drawing helpers
ASPECT = [1.0]
APPROX: list[str] = []   # images read with the boundary-tolerant method since the last saved figure     # height / width of the current scene, set by Report


def map_axes(n: int, extra_rows: int = 0, width: float = 12.0):
    rows = 1 + extra_rows
    row_h = width / n * ASPECT[0] * 1.08 + 0.45          # map height + title
    height = row_h * rows + 1.1                           # + legend
    fig, axes = plt.subplots(rows, n, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.45 / height, bottom=1.1 / height,
                        wspace=0.04, hspace=0.45 / row_h)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    return fig, axes


def show(ax, grid, colors, title):
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, interpolation="nearest")
    ax.set_title(title, color=INK, pad=6)


def class_legend(fig, names, cols, extra=(), ncol=None, y=None):
    handles = [Patch(facecolor=c, edgecolor="#9e9e9e", lw=0.4, label=n) for n, c in zip(names, cols)]
    handles += [Patch(facecolor=c, edgecolor="#9e9e9e", lw=0.4, label=n) for n, c in extra]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=ncol or min(6, len(handles)),
               fontsize=11, handlelength=1.2, columnspacing=1.2)


def grouped_bars(ax, groups, series, values, colors, width=0.8, label_fmt=None):
    """values[s][g]; one cluster per group, one bar per series."""
    k = len(series)
    bw = width / k
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = [values[s].get(g, np.nan) for g in groups]
        bars = ax.bar(x - width / 2 + bw * (i + 0.5), v, bw * 0.9, color=colors[s], label=s, edgecolor="white", lw=0.6)
        if label_fmt:
            for b, val in zip(bars, v):
                if not math.isnan(val):
                    ax.annotate(label_fmt(val), (b.get_x() + b.get_width() / 2, val), xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


def model_legend(fig, models, extra=()):
    handles = [Patch(facecolor=MODEL_COLOR[m], label=m) for m in models] + list(extra)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), fontsize=12)


def target_line(ax, t):
    ax.axhline(t, color=INK, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"target\n{t:.2f}", (1.0, t), xycoords=("axes fraction", "data"), xytext=(4, 0),
                textcoords="offset points", ha="left", va="center", fontsize=10, color=INK)


# ------------------------------------------------------------------ the figures
class Report:
    def __init__(self, suite: str):
        self.suite, self.meta = suite, META[suite]
        self.res = ROOT / "examples" / suite / "results"
        self.out = ROOT / "examples" / suite / "report"
        self.out.mkdir(parents=True, exist_ok=True)
        for old in self.out.glob("fig*.png"):
            old.unlink()
        self.H, self.W = self.meta["scene"]
        ASPECT[0] = self.H / self.W
        self.C = self.meta["classes"]
        self.cols = class_colors(self.C)
        self.unc = uncertain_color(self.cols)
        self.names = self.meta.get("class_names") or [f"Class {i}" for i in range(self.C)]
        self.figs: list[dict] = []
        self.stats: dict = {}

    # every figure goes through here so numbering follows the page order
    def save(self, fig, name: str, section: str, caption: str):
        n = len(self.figs) + 1
        fname = f"fig{n:02d}_{name}.png"
        if name == "classification_maps":
            self.baseline_approx = bool(APPROX)
        if APPROX or (name == "class_area" and getattr(self, "baseline_approx", False)):
            caption += (" The run saved these maps with smoothing, so they were read back using the purest pixel "
                        "of each scene pixel; along class boundaries a pixel may differ from the run's map"
                        + (" and the counts are approximate (within a few per cent)." if name == "class_area" else "."))
            APPROX.clear()
        fig.savefig(self.out / fname)
        plt.close(fig)
        self.figs.append({"n": n, "file": fname, "section": section, "caption": caption})

    def short_names(self):
        return [n if len(n) <= 18 else n[:16] + "…" for n in self.names]

    # 1 ---------------------------------------------------------------- scene and reference data
    def scene(self):
        gt = recover(one(self.res, "ground_truth_label_map.png"), ["#000000"] + self.cols, self.H, self.W)
        rgb_png = one(self.res, "scene_rgb.png")
        if gt is None:
            return
        self.gt = gt                       # 0 = unlabelled, k = class k-1
        counts = [int((gt == k + 1).sum()) for k in range(self.C)]
        self.stats["labelled_per_class"] = dict(zip(self.names, counts))
        self.stats["labelled_total"] = int(sum(counts))
        fig = plt.figure(figsize=(14, 4.9), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.15, wspace=0.06)
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
        ax0, ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        for ax in (ax0, ax1):
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        if rgb_png:
            box = panels(rgb_png, fill=0.9)
            img = Image.open(rgb_png).convert("RGB")
            if box:
                img = img.crop(box[0])
            ax0.imshow(img.resize((self.W * 4, self.H * 4), Image.NEAREST))
        ax0.set_title("(a) RGB composite")
        show(ax1, gt, ["#000000"] + self.cols, "(b) Reference labels")
        y = np.arange(self.C)[::-1]
        ax2.barh(y, counts, color=self.cols, edgecolor="#9e9e9e", lw=0.4, height=0.75)
        ax2.set_yticks(y, self.short_names(), fontsize=10.5)
        ax2.grid(axis="y", visible=False)
        for yy, c in zip(y, counts):
            ax2.annotate(f"{c:,}", (c, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK2)
        ax2.set_xlim(0, max(counts) * 1.18)
        ax2.set_xlabel("labelled pixels")
        ax2.set_title("(c) Labelled pixels per class")
        self.save(fig, "scene", "scene",
                  f"The {self.meta['name']} scene ({self.H}×{self.W} pixels, {self.meta['bands']} bands). "
                  "(a) approximate RGB composite, (b) reference (ground-truth) map, black = unlabelled, "
                  f"(c) number of labelled pixels in each of the {self.C} classes. "
                  "The colours in (c) are the class colours used in every map below.")

    # 2 ---------------------------------------------------------------- baseline classification maps
    def baseline_maps(self, acc: dict):
        grids = {}
        for key, s in MODELS:
            g = None    # chained runs may hold several copies (a later stage re-renders the map smaller): largest first;
            # stage 03 saves maps of the same name for ensemble member 1 (kept under ensemble_training/): last
            for cand in sorted((self.res / "figures").rglob(f"{key}_initial_classification.png"),
                               key=lambda p: ("ensemble_training" in p.parts, -Image.open(p).size[0])):
                g = recover(cand, ["#000000"] + self.cols, self.H, self.W, quiet=True)
                if g is not None:
                    break
            if g is not None:
                grids[s] = g - 1                     # back to class index (-1 never occurs: every pixel is predicted)
        n_img = sum(1 for key, _ in MODELS if any((self.res / "figures").rglob(f"{key}_initial_classification.png")))
        if not grids or len(grids) < n_img:     # show the three maps the same way: cut-out panels if any can't be read
            self.baseline_panels(acc)
            return
        self.base = grids
        fig, axes = map_axes(len(grids) + 1, width=13)
        show(axes[0, 0], self.gt, ["#000000"] + self.cols, "Reference labels")
        for ax, (s, g) in zip(axes[0, 1:], grids.items()):
            a = acc.get(s, {}).get("accuracy")
            show(ax, g, self.cols, f"{s}" + (f" — accuracy {a:.3f}" if a and not math.isnan(a) else ""))
        class_legend(fig, self.names, self.cols, ncol=6, y=0.06)
        self.save(fig, "classification_maps", "classification",
                  "Full-scene classification maps of the three baseline backbones next to the reference labels. "
                  "Every pixel of the scene is classified, including the unlabelled (black) background, so the "
                  "maps also show how each model extrapolates. Accuracy is measured on held-out pixels only.")
        # predicted area per class
        vals = {s: {n: int((g == k).sum()) for k, n in enumerate(self.short_names())} for s, g in grids.items()}
        ref = {n: c for n, c in zip(self.short_names(), self.stats["labelled_per_class"].values())}
        self.stats["predicted_pixels_per_class"] = {s: dict(zip(self.names, v.values())) for s, v in vals.items()}
        fig, ax = plt.subplots(figsize=(13, 4.2))
        grouped_bars(ax, self.short_names(), list(grids), vals, MODEL_COLOR)
        ax.scatter(np.arange(self.C), [ref[n] for n in self.short_names()], marker="_", s=260, color=INK, lw=2,
                   zorder=5, label="labelled pixels (reference)")
        ax.set_ylabel("pixels in the scene")
        ax.tick_params(axis="x", labelrotation=35, labelsize=10.5)
        plt.setp(ax.get_xticklabels(), ha="right")
        from matplotlib.lines import Line2D
        model_legend(fig, list(grids), extra=[Line2D([], [], color=INK, marker="_", ls="", ms=14, mew=2,
                                                     label="labelled reference pixels")])
        ax.set_title("Pixels assigned to each class over the whole scene")
        self.save(fig, "class_area", "classification",
                  "How many of the scene's pixels each backbone assigns to every class, counted on the maps above "
                  "(bars), against the number of labelled reference pixels of that class (black ticks). "
                  "The bars are larger than the ticks because the maps also cover the unlabelled background.")

    def baseline_panels(self, acc: dict):
        """Fallback: the maps cannot be read back pixel by pixel (saved with smoothing at < 2 image pixels per
        scene pixel, or smaller than the scene), so show the run's own map panels cut out unchanged."""
        crops = {}
        for key, s in MODELS:
            cands = sorted((self.res / "figures").rglob(f"{key}_initial_classification.png"),
                           key=lambda p: ("ensemble_training" in p.parts, -Image.open(p).size[0]))
            g = crop(cands[0]) if cands else None
            if g is not None:
                crops[s] = g
        if not crops or getattr(self, "gt", None) is None:
            return
        fig, axes = map_axes(len(crops) + 1, width=13)
        show(axes[0, 0], self.gt, ["#000000"] + self.cols, "Reference labels")
        for ax, (s, g) in zip(axes[0, 1:], crops.items()):
            a = acc.get(s, {}).get("accuracy")
            ax.imshow(g, interpolation="nearest", aspect=(self.H / self.W) / (g.shape[0] / g.shape[1]))
            ax.set_title(f"{s}" + (f" — accuracy {a:.3f}" if a and not math.isnan(a) else ""), color=INK, pad=6)
        class_legend(fig, self.names, self.cols, ncol=6, y=0.06)
        flat = [s for s, g in crops.items() if np.ptp(g[..., :3].reshape(-1, 3), axis=0).max() <= 8]
        note = ""
        if flat:
            note = (" " + " and ".join(flat) + ("'s map assigns" if len(flat) == 1 else "'s maps assign") +
                    " every pixel of the scene to one class although the test accuracy above is far higher than that "
                    "class's share; the map is shown exactly as the run saved it.")
        self.save(fig, "classification_maps", "classification",
                  "Full-scene classification maps of the three baseline backbones next to the reference labels. "
                  "Every pixel of the scene is classified, including the unlabelled (black) background. Accuracy is "
                  "measured on held-out pixels only. The three maps are the panels of the run's own figures, cut out "
                  "unchanged: the run saved them smaller than the scene or with smoothing, too coarse to read every "
                  "pixel back exactly, so no per-class pixel counts are given for this dataset." + note)

    # 3 ---------------------------------------------------------------- conformal prediction
    def conformal(self):
        rs = csv_rows(self.res, "summary_metrics.csv")
        if not rs:
            return
        methods = [("SplitConformal", "Split CP"), ("RAPS", "RAPS"), ("ClassConditionalConformal", "Class-cond."),
                   ("ClusteredConformal", "Clustered"), ("RC3P", "RC3P")]
        by = {(r["method"], short(r["model_name"])): r for r in rs}
        methods = [(m, l) for m, l in methods if any((m, s) in by for _, s in MODELS)]
        target = num(rs[0]["target_coverage"])
        cov = {s: {l: num(by[(m, s)]["empirical_coverage"]) for m, l in methods if (m, s) in by} for _, s in MODELS}
        size = {s: {l: num(by[(m, s)]["avg_set_size"]) for m, l in methods if (m, s) in by} for _, s in MODELS}
        labels = [l for _, l in methods]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.0))
        fig.subplots_adjust(wspace=0.26)        # room for the target label beside (a)
        grouped_bars(a1, labels, [s for _, s in MODELS], cov, MODEL_COLOR)
        a1.set_ylim(min(0.8, min(v for d in cov.values() for v in d.values()) - 0.03), 1.01)
        target_line(a1, target)
        a1.set_ylabel("empirical coverage")
        a1.set_title("(a) Coverage on held-out pixels")
        grouped_bars(a2, labels, [s for _, s in MODELS], size, MODEL_COLOR, label_fmt=lambda v: f"{v:.1f}")
        a2.set_ylabel("average prediction-set size (classes)")
        a2.set_title(f"(b) Average set size (out of {self.C} classes)")
        model_legend(fig, [s for _, s in MODELS])
        self.save(fig, "conformal_summary", "conformal",
                  f"Five conformal methods at target coverage {target:.2f}. (a) fraction of held-out pixels whose "
                  "prediction set contains the true class; the dashed line is the target. (b) the price paid for "
                  "that coverage: the average number of classes in a set (smaller is more informative).")
        # per-class coverage, split CP
        pc = [r for r in csv_rows(self.res, "per_class_coverage.csv") if r.get("method") == "SplitConformal"]
        if pc:
            vals = {s: {} for _, s in MODELS}
            for r in pc:
                s, k = short(r["model_name"]), int(num(r["class_id"]))
                if s and 0 <= k < self.C and num(r["support_count"]) > 0:
                    vals[s][self.short_names()[k]] = num(r["class_coverage"])
            groups = [n for n in self.short_names() if any(n in v for v in vals.values())]
            fig, ax = plt.subplots(figsize=(13, 3.8))
            grouped_bars(ax, groups, [s for _, s in MODELS], vals, MODEL_COLOR)
            target_line(ax, target)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("coverage within the class")
            ax.tick_params(axis="x", labelrotation=35, labelsize=10.5)
            plt.setp(ax.get_xticklabels(), ha="right")
            model_legend(fig, [s for _, s in MODELS])
            missing = [n for n in self.short_names() if n not in groups]
            self.save(fig, "conformal_per_class", "conformal",
                      "Split conformal prediction, coverage computed separately for each class. Overall coverage "
                      "can meet the target while individual classes fall short; class-conditional CP and RC3P are "
                      "designed to fix exactly this."
                      + (f" Classes without held-out pixels are omitted ({', '.join(missing)})." if missing else ""))
        # uncertainty maps: split CP and SACP 5x5 per model
        rows = []
        for label, pattern in (("Split CP", "Split_{}_3.png"), ("SACP 5×5", "conformal_reports_SACP_ws5_all_models/SACP_{}_3.png")):
            grids = {}
            for _, s in MODELS:
                p = one(self.res, pattern.format(s))
                g = recover(p, self.cols + [self.unc], self.H, self.W, quiet=True)
                if g is None:                   # image smaller than the scene: show the run's panel as saved
                    g = crop(p)
                if g is not None:
                    grids[s] = g
            if grids:
                rows.append((label, grids))
        if rows:
            n = max(len(g) for _, g in rows)
            fig, axes = map_axes(n, extra_rows=len(rows) - 1, width=12)
            share = {}
            for r, (label, grids) in enumerate(rows):
                for c, (s, g) in enumerate(grids.items()):
                    if g.ndim == 3:             # cropped panel: no pixel count; drawn at the scene's proportions
                        axes[r, c].imshow(g, interpolation="nearest", aspect=(self.H / self.W) / (g.shape[0] / g.shape[1]))
                        axes[r, c].set_title(f"{label} — {s}", color=INK, pad=6)
                        continue
                    u = float((g == self.C).mean())
                    share.setdefault(label, {})[s] = u
                    show(axes[r, c], g, self.cols + [self.unc], f"{label} — {s}: {u:.0%} uncertain")
            if share:
                self.stats["conformal_uncertain_share"] = share
            self.stats["conformal_maps_cropped"] = any(g.ndim == 3 for _, gr in rows for g in gr.values())
            class_legend(fig, self.names, self.cols, extra=[("uncertain (set has > 1 class)", self.unc)], ncol=6, y=0.04)
            self.save(fig, "conformal_maps", "conformal",
                      f"Where the models are unsure, at {target:.0%} coverage. A pixel keeps its class colour when "
                      "its prediction set holds a single class and turns grey when the set holds two or more. "
                      "Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which "
                      "smooths the conformal scores over neighbouring pixels."
                      + (" The maps are the panels of the run's own figures, cut out unchanged: the run saved them "
                         "smaller than the scene, so they cannot be redrawn pixel by pixel."
                         if self.stats["conformal_maps_cropped"] else ""))

    # 4 ---------------------------------------------------------------- SACP window size
    def sacp(self):
        rs = csv_rows(self.res, "combined_summary_all_windows.csv", where=lambda r: r.get("method") == "SACP")
        if not rs:
            rs = [r for w in (3, 5, 7, 9, 11) for r in csv_rows(self.res, f"summary_metrics_SACP_ws{w}.csv")]
        if not rs:
            return
        target = num(rs[0]["target_coverage"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
        fig.subplots_adjust(wspace=0.36)        # room for the labels beside (a)
        ends1, ends2 = [], []
        for _, s in MODELS:
            pts = sorted((int(num(r["window_size"])), num(r["empirical_coverage"]), num(r["avg_set_size"]))
                         for r in rs if short(r["model_name"]) == s)
            if not pts:
                continue
            w, c, z = zip(*pts)
            a1.plot(w, c, "-o", color=MODEL_COLOR[s], lw=2, ms=7, label=s)
            a2.plot(w, z, "-o", color=MODEL_COLOR[s], lw=2, ms=7, label=s)
            ends1.append((w[-1], c[-1], s))
            ends2.append((w[-1], z[-1], s))
        target_line(a1, target)
        for a, ends in ((a1, ends1), (a2, ends2)):      # line-end labels, pushed apart when the lines almost meet
            lo, hi = a.get_ylim()
            pt = (hi - lo) / (a.get_position().height * fig.get_figheight() * 72)
            last = None
            for x, v, s in sorted(ends, key=lambda e: e[1]):
                at = v if last is None else max(v, last + 13 * pt)
                a.annotate(s, (x, v), xytext=(8, (at - v) / pt), textcoords="offset points", va="center", fontsize=11)
                last = at
            a.set_ylim(lo, hi)
        wins = sorted({int(num(r["window_size"])) for r in rs})
        for a in (a1, a2):
            a.set_xticks(wins, [f"{w}×{w}" for w in wins])
            a.set_xlabel("SACP window")
        a1.set_ylabel("empirical coverage")
        a1.set_title("(a) Coverage")
        a2.set_ylabel("average set size")
        a2.set_title("(b) Average set size")
        self.save(fig, "sacp_windows", "sacp",
                  "Spatially-aware conformal prediction (SACP) for growing neighbourhood windows. Each line is one "
                  "backbone; the dashed line is the target coverage.")

    # 5 ---------------------------------------------------------------- multi-CP
    def multicp(self):
        grids, unc = {}, {}
        for key, s in MODELS:
            g = recover(one(self.res, f"{key}_MultiHead_RAPS_prediction_map_clean.png"), self.cols + [self.unc], self.H, self.W)
            if g is None:      # some runs keep the map only inside multicp_results.xlsx (sheet <key[:10]>_RAPS)
                sheet = f"{key}_MultiHead"[:10]
                for cand in sorted((self.res / "figures" / "reports").glob(f"multicp_results/{sheet}_RAPS_*.png")):
                    if panels(cand):
                        g = recover(cand, self.cols + [self.unc], self.H, self.W, quiet=True)
                        if g is not None:
                            break
            if g is not None:
                grids[s] = g
        if not grids:
            return
        fig, axes = map_axes(len(grids), width=12)
        for ax, (s, g) in zip(axes[0], grids.items()):
            unc[s] = float((g == self.C).mean())
            show(ax, g, self.cols + [self.unc], f"{s}: {unc[s]:.0%} of pixels uncertain")
        class_legend(fig, self.names, self.cols, extra=[("uncertain", self.unc)], ncol=6, y=0.06)
        self.save(fig, "multicp_maps", "multicp",
                  "Multi-head conformal prediction (RAPS score). Each backbone has several prediction heads; a "
                  "pixel's joint set is the Bonferroni intersection of the heads' sets. Pixels whose joint set "
                  "holds more than one class are grey.")
        groups = self.short_names() + ["uncertain"]
        vals = {s: {**{n: int((g == k).sum()) for k, n in enumerate(self.short_names())}, "uncertain": int((g == self.C).sum())}
                for s, g in grids.items()}
        self.stats["multicp_pixels_per_class"] = {s: {**{n: int((g == k).sum()) for k, n in enumerate(self.names)},
                                                      "uncertain": int((g == self.C).sum())} for s, g in grids.items()}
        self.stats["multicp_uncertain_share"] = unc
        fig, ax = plt.subplots(figsize=(13, 4.2))
        grouped_bars(ax, groups, list(grids), vals, MODEL_COLOR)
        ax.set_ylabel("pixels")
        ax.tick_params(axis="x", labelrotation=35, labelsize=10.5)
        plt.setp(ax.get_xticklabels(), ha="right")
        model_legend(fig, list(grids))
        ax.set_title("Pixels per class after Multi-CP (certain pixels) and uncertain pixels")
        self.save(fig, "multicp_pixel_counts", "multicp",
                  "Pixel counts read from the maps above: for each class, the pixels confidently assigned to it "
                  "by each backbone, and (last group) the pixels left uncertain.")

    # 6 ---------------------------------------------------------------- credal
    def credal(self):
        sources = (("CREDIT", "{}_CREDIT_spatial_maps.png", "credit_evaluation_summary.csv"),
                   ("CreDE", "{}_CreDE_spatial_maps.png", "CreDE_Master_Summary.csv"))
        means = {}
        for label, _, table in sources:
            for r in csv_rows(self.res, table):
                s = short(r.get("Model", ""))
                if s:
                    means.setdefault(label, {})[s] = {k: num(r.get(f"Mean_{k}")) for k in ("AU", "EU", "TU")}
        if means:
            fig, axes = plt.subplots(1, len(means), figsize=(12, 3.8), sharey=True, squeeze=False)
            for ax, (label, d) in zip(axes[0], means.items()):
                vals = {s: d[s] for s in d}
                grouped_bars(ax, ["AU", "EU", "TU"], list(vals), vals, MODEL_COLOR, label_fmt=lambda v: f"{v:.2f}")
                ax.set_xticks(range(3), ["aleatoric (AU)", "epistemic (EU)", "total (TU)"])
                ax.set_title(f"{label}")
            axes[0, 0].set_ylabel("mean uncertainty (as reported by the run)")
            model_legend(fig, list(next(iter(means.values()))))
            self.save(fig, "credal_decomposition", "credal",
                      "Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an "
                      "aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic "
                      "part (EU, disagreement that comes from the model's limited knowledge).")
        rows = []
        for label, pattern, _ in sources:
            grids = {}
            for key, s in MODELS:
                p = one(self.res, pattern.format(key))
                if p is None:
                    continue
                pan = panels(p)
                if len(pan) < 4:
                    continue
                # credal maps are saved with smoothing; up to 2 % of cells (class boundaries) may be blends
                base = recover(p, self.cols, self.H, self.W, box=pan[0], min_ok=0.98)
                eu = recover(p, BINARY, self.H, self.W, box=pan[2], min_ok=0.98)
                if base is not None and np.bincount(base.ravel()).max() > 0.9 * base.size:
                    print(f"  ! {p.name}: panel 1 is ≥90% one colour, not a class map (different panel layout), not used")
                    base = None
                if base is not None and eu is not None:
                    grids[s] = np.where(eu == 1, self.C, base)
            if grids:
                rows.append((label, grids))
        if rows:
            # one column per backbone, so CREDIT and CreDE of the same backbone are always one above the other;
            # side by side only when both methods have the same single backbone
            cols = [s for _, s in MODELS if any(s in g for _, g in rows)]
            single = len(cols) == 1
            fig, axes = (map_axes(len(rows), width=9) if single
                         else map_axes(len(cols), extra_rows=len(rows) - 1, width=12))
            share = {}
            for r, (label, grids) in enumerate(rows):
                for s, g in grids.items():
                    u = float((g == self.C).mean())
                    share.setdefault(label, {})[s] = u
                    ax = axes[0, r] if single else axes[r, cols.index(s)]
                    show(ax, g, self.cols + [self.unc], f"{label} — {s}: {u:.0%} high EU")
            missing = [f"{label} {s}" for label, grids in rows for s in cols if s not in grids]
            self.stats["credal_high_eu_share"] = share
            class_legend(fig, self.names, self.cols, extra=[("epistemic uncertainty > 0.2", self.unc)], ncol=6, y=0.04)
            self.save(fig, "credal_maps", "credal",
                      "Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's "
                      "threshold) in grey. " + ("Left" if single else "Top") + ": CREDIT (single network with credal "
                      "output). " + ("Right" if single else "Bottom") + ": CreDE (credal set from a deep ensemble)."
                      + (" Empty panels (" + ", ".join(missing) + "): the run's map image could not be read back "
                         "exactly, so it is not redrawn here; it is among the figures as saved by the run." if missing else ""))

    # 7 ---------------------------------------------------------------- DAPM
    def dapm(self):
        grids = {}
        for key, s in MODELS:
            mask = recover(one(self.res, f"{key}_Class___Uncertain_Mask.png"), self.cols + [self.unc], self.H, self.W)
            if mask is not None:          # the run saved the class map with the uncertain pixels already marked
                grids[s] = mask
                continue
            cls = recover(one(self.res, f"models/{key}_classification.png") or one(self.res, f"{key}_classification.png"),
                          ["#000000"] + self.cols, self.H, self.W)
            flag = recover(one(self.res, f"dapm_full_reports_all_models/DAPM_{s}_1.png"), BINARY, self.H, self.W)
            if cls is not None and flag is not None:
                grids[s] = np.where(flag == 1, self.C, cls - 1)
        if not grids:
            return
        fig, axes = map_axes(len(grids), width=12)
        share = {}
        for ax, (s, g) in zip(axes[0], grids.items()):
            share[s] = float((g == self.C).mean())
            show(ax, g, self.cols + [self.unc], f"{s}: {share[s]:.0%} uncertain")
        self.stats["dapm_uncertain_share"] = share
        class_legend(fig, self.names, self.cols, extra=[("uncertain (flip rate > 0.05)", self.unc)], ncol=6, y=0.06)
        self.save(fig, "dapm_maps", "dapm",
                  "DAPM (diffusion-based) classification of the whole scene. For every pixel 30 samples are drawn; "
                  "the pixel is uncertain (grey) when more than 5 % of the samples change its predicted class.")

    def run(self, acc: dict) -> dict:
        print(f"{self.suite}:")
        self.scene()
        if hasattr(self, "gt"):
            self.baseline_maps(acc)
        self.conformal()
        self.sacp()
        self.multicp()
        self.credal()
        self.dapm()
        info = {"suite": self.suite, "figures": self.figs, "stats": self.stats, "class_names": self.names}
        (self.out / "figures.json").write_text(json.dumps(info, indent=1))
        for f in self.figs:
            print(f"  fig {f['n']:2d} {f['file']}")
        return info


def main() -> None:
    sys.path.insert(0, str(ROOT / "tools/release"))
    from build_pages import classification  # baseline accuracy from the stage-00 notebook output

    for suite in sys.argv[1:]:
        res = ROOT / "examples" / suite / "results"
        _, acc = classification(res)
        Report(suite).run(acc)


if __name__ == "__main__":
    main()
