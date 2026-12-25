"""E2 figures from src/e2_decompose.py output.
  lexical_share_<mode>.pdf/png  main figure: lexical share vs how common the name is, coloured by appearance group
  ap_gap_<mode>.pdf/png         per class: AP with the name, with the best name-free prompt, and supervised
Each point is one class: the median over the detectors (all detectors are in the CSVs). Person is left out.
Run: PYTHONPATH=src python src/plots/e2_figures.py --e2 rsud20k=results/e2-rsud20k_x bnvd=results/e2-bnvd_x --out figures
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
COLORS = {"familiar": "#257de0", "unfamiliar": "#f47230", "borderline": "#00b894"}
MARKERS = {"familiar": "o", "unfamiliar": "s", "borderline": "D"}
YLIM = (-1.0, 1.0)
plt.rcParams.update({"font.size": 9, "text.color": "#191919", "axes.labelcolor": "#191919", "axes.edgecolor": "#bbbbbb",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def familiarity():
    """{class: CC3M count of its P0 name}, {class: appearance group}, both frozen 2026-12-25."""
    p0 = {c: e["P0"].lower() for c, e in json.loads((ROOT / "prompts/v1.json").read_text(encoding="utf-8"))["classes"].items()}
    n = {r["term"].lower(): int(r["count"]) for r in rows(ROOT / "results/name-freq_20261209-1812_e50a708/name_freq.csv")
         if r["corpus"] == "cc3m_train"}
    cell = {r["class"]: r["cell"] for r in rows(ROOT / "results/appearance-cells_e862da9/cells.csv") if r["country"] == "bangladesh"}
    return {c: n[t] for c, t in p0.items()}, cell


def per_class(path, mode, col):
    vals = {}
    for r in rows(Path(path) / "decomposition.csv"):
        if r["mode"] == mode and r["class"] != "person" and r[col] not in ("", "nan"):
            vals.setdefault(r["class"], []).append(float(r[col]))
    # A share is undefined where zero-shot beats the supervised detector; skip classes defined for under 3 of 5 detectors.
    return {c: median(v) for c, v in vals.items() if len(v) >= 3}


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def share_figure(e2, mode, out):
    freq, cell = familiarity()
    fig, axes = plt.subplots(1, len(e2), figsize=(4.3 * len(e2), 4), sharey=True, squeeze=False)
    for ax, (name, path) in zip(axes[0], e2):
        ax.axhline(0, color="#bbbbbb", lw=1)
        ax.axvline(100, color="#bbbbbb", lw=1, ls=":")
        pts = sorted((freq[c] + 1, y, c) for c, y in per_class(path, mode, "lexical_share").items())
        for x, y, c in pts:
            ax.scatter(x, min(max(y, YLIM[0]), YLIM[1]), s=46, color=COLORS[cell[c]], marker=MARKERS[cell[c]],
                       edgecolor="white", linewidth=1, zorder=3)
        # Points sit at their true count. Labels of names with similar counts are stacked so they do not overlap.
        placed = []
        for x, y, c in sorted(pts, key=lambda p: p[1]):
            shown = min(max(y, YLIM[0]), YLIM[1])
            ly = max([shown] + [q + 0.065 for px, q in placed if max(x, px) / min(x, px) < 30])
            placed.append((x, ly))
            ax.annotate(c + ("" if shown == y else f" ({y:.1f})"), (x, shown), xytext=(x * 1.6, ly), fontsize=7,
                        va="center", color="#666666", arrowprops={"arrowstyle": "-", "color": "#cccccc", "lw": 0.6})
        ax.set(xscale="log", xlim=(0.6, 1e6), ylim=(YLIM[0] - .1, YLIM[1] + .15), title=name,
               xlabel="Name count in 3.3M captions + 1 (log)")
        ax.grid(axis="y", color="#efefef", lw=0.8, zorder=0)
    axes[0][0].set_ylabel("Lexical share of the gap (median of detectors)")
    fig.legend([plt.Line2D([], [], ls="", marker=MARKERS[k], color=COLORS[k]) for k in COLORS],
               [f"{k} appearance" for k in COLORS], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    save(fig, out, f"lexical_share_{mode}")


def gap_figure(e2, mode, out):
    cols = [("AP_P0", "local name (P0)", "#f47230", "o"), ("AP_best_name_free", "best name-free prompt", "#257de0", "s"),
            ("AP_sup", "supervised", "#666666", "|")]
    fig, axes = plt.subplots(1, len(e2), figsize=(4.3 * len(e2), 4.6), squeeze=False)
    for ax, (name, path) in zip(axes[0], e2):
        v = {col: per_class(path, mode, col) for col, *_ in cols}
        order = sorted(v["AP_P0"], key=lambda c: v["AP_P0"][c])
        for i, c in enumerate(order):
            xs = [v[col][c] for col, *_ in cols]
            ax.plot([min(xs), max(xs)], [i, i], color="#dddddd", lw=2, zorder=1)
            for (col, _, color, mk), x in zip(cols, xs):
                ax.scatter(x, i, s=90 if mk == "|" else 40, color=color, marker=mk, zorder=3,
                           **({} if mk == "|" else {"edgecolor": "white", "linewidth": 1}))
        ax.set(yticks=range(len(order)), yticklabels=order, xlim=(-2, 100), title=name, xlabel="AP@[.5:.95], median of detectors")
        ax.grid(axis="x", color="#efefef", lw=0.8, zorder=0)
    fig.legend([plt.Line2D([], [], ls="", marker=m, color=k, markeredgewidth=2 if m == "|" else 0, markersize=8) for *_, k, m in cols],
               [l for _, l, *_ in cols], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    save(fig, out, f"ap_gap_{mode}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2", nargs="+", required=True, help="name=folder ...")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, dest = [x.split("=", 1) for x in a.e2], Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    for m in ("single", "full"):
        share_figure(runs, m, dest)
        gap_figure(runs, m, dest)
