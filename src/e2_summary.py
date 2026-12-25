"""Group summary of an E2 run: lexical gain by name-familiarity group, P1 and Bangla-script (P5) results.
Groups are the frozen name axis (P0 count in CC3M >= 100 = familiar); person is left out (reference class).
P1 (English category) is not name-free, so its gain is exploratory and not part of the frozen lexical gain.
Run: PYTHONPATH=src python src/e2_summary.py results/e2-rsud20k_x     Out: <run>/summary.json (also printed)
"""
import json
import sys
from pathlib import Path
from statistics import mean, median

from plots.e2_figures import familiarity, rows


def main(run):
    freq, _ = familiarity()
    dec = [r for r in rows(run / "decomposition.csv") if r["class"] != "person"]
    ap = {(r["mode"], r["model"], r["condition"], r["class"]): float(r["AP"]) for r in rows(run / "ap.csv")}
    out = {}
    for mode in ("single", "full"):
        for group, want in (("familiar name", True), ("unfamiliar name", False)):
            cells = [r for r in dec if r["mode"] == mode and (freq[r["class"]] >= 100) == want]
            s = {"classes": sorted({r["class"] for r in cells}), "cells (class x model)": len(cells)}
            for k in ("lexical_gain", "p2_gain"):
                s[k] = {"median": round(median(float(r[k]) for r in cells), 2),
                        "CI above 0": sum(float(r[k + "_lo"]) > 0 for r in cells),
                        "CI below 0": sum(float(r[k + "_hi"]) < 0 for r in cells)}
            # No share where zero-shot already matches the supervised detector (no gap to divide by).
            shares = [float(r["lexical_share"]) for r in cells if r["lexical_share"] != "nan"]
            s["median lexical_share"] = round(median(shares), 2)
            s["cells without a gap"] = len(cells) - len(shares)
            p1 = [ap[mode, r["model"], "P1", r["class"]] - float(r["AP_P0"]) for r in cells
                  if (mode, r["model"], "P1", r["class"]) in ap]
            s["exploratory: median P1 - P0"] = round(median(p1), 2) if p1 else None
            owl = {r["class"] for r in cells if r["model"] == "owlv2"}
            ap7 = {(p, c): mean(v for k, v in ap.items() if k[:2] == (mode, "owlv2") and k[2].startswith(p) and k[3] == c)
                   for p in ("P0", "P2", "P7.k1", "P7.k5") for c in owl}
            s["exploratory: OWLv2 median AP"] = {p: round(median(ap7[p, c] for c in owl), 2) for p in ("P0", "P2", "P7.k1", "P7.k5")}
            s["exploratory: OWLv2 classes with P7.k5 > P0"] = f"{sum(ap7['P7.k5', c] > ap7['P0', c] for c in owl)} of {len(owl)}"
            out[f"{mode} / {group}"] = s
        p5 = {m: [v for k, v in ap.items() if k[0] == mode and k[2] == "P5" and k[1] == m and k[3] != "person"]
              for m in sorted({k[1] for k in ap})}
        out[f"{mode} / P5 Bangla script AP"] = {m: {"median": round(median(v), 2), "max": max(v)} for m, v in p5.items() if v}
        out[f"{mode} / C1 nonce vs P0 (car)"] = {m: [ap[mode, m, "C1", "car"], ap[mode, m, "P0", "car"]]
                                                 for m in p5 if (mode, m, "C1", "car") in ap}
    (run / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
