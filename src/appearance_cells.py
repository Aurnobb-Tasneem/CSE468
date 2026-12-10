"""Appearance axis of the 2x2: familiar / borderline / unfamiliar per class and country, from the
DINOv2 kNN results of appearance_sim.py (no GPU, runs in seconds).

Rule (user decision 2026-12-10, "borderline group"): take the share of a class's crops whose kNN vote goes
to its own COCO counterpart, and use the lowest share over that country's datasets.
  >= 0.80 familiar | 0.70-0.80 borderline (reported separately in E2) | < 0.70 or no counterpart: unfamiliar.
Person is a reference class and is left off the appearance axis.

Run: python src/appearance_cells.py   (writes results/appearance-cells_<commit>/)
"""
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {  # country -> (label_map key, appearance_sim.csv)
    "bangladesh": [("rsud20k", "results/appearance-v2_20261209-0041_218a668/rsud20k/appearance_sim.csv"),
                   ("bangladeshi-native", "results/appearance-bnvd_20261209-1738_94370af/bnvd/appearance_sim.csv")],
    "india": [("bmd45", "results/appearance-bmd45_20261209-2055_068d70f/bmd45/appearance_sim.csv")],
}
# Shared class -> COCO class. COCO labels pickups as trucks; microbus counts as car (user decision 2026-12-10). Minibus has no counterpart until the taxonomy review
# decides its label (bmd45 "minibus?"); if it is mapped to bus, its share is the BMD-45 Mini-bus row.
COUNTERPART = {"car": "car", "motorcycle": "motorcycle", "bicycle": "bicycle", "bus": "bus", "truck": "truck",
               "pickup": "truck", "microbus": "car"}
FAMILIAR, BORDERLINE = 0.80, 0.70


def cell(share):
    if share is None or share < BORDERLINE:
        return "unfamiliar"
    return "familiar" if share >= FAMILIAR else "borderline"


def main():
    lmaps = json.loads((ROOT / "configs/label_map.json").read_text(encoding="utf-8"))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    rows = []
    for country, sources in SOURCES.items():
        shares = {}  # shared class -> {dataset: own share, None if its counterpart did not win the vote}
        for key, path in sources:
            for r in csv.DictReader(open(ROOT / path, encoding="utf-8")):
                if r["encoder"] != "dinov2":
                    continue
                shared = lmaps[key][r["class"]].rstrip("?")
                if shared == "person":
                    continue
                own = float(r["knn_share"]) if COUNTERPART.get(shared) == r["knn_nearest"] else None
                per = shares.setdefault(shared, {})
                # several BMD-45 raw classes map to car: keep the worst one, as with datasets
                old = per.get(key, 1.0)
                per[key] = None if own is None or old is None else min(own, old)
        for shared, per in sorted(shares.items()):
            vals = list(per.values())
            low = None if shared not in COUNTERPART or None in vals else min(vals)
            rows.append({"country": country, "class": shared, "coco_counterpart": COUNTERPART.get(shared, ""),
                         "own_share_by_dataset": json.dumps(per), "min_own_share": low, "cell": cell(low)})
    got = {(r["country"], r["class"]): r["cell"] for r in rows}
    assert got[("bangladesh", "car")] == "familiar" and got[("bangladesh", "CNG")] == "unfamiliar"
    out = ROOT / f"results/appearance-cells_{commit}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cells.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps({"commit": commit, "sources": SOURCES, "counterpart": COUNTERPART,
                                               "familiar": FAMILIAR, "borderline": BORDERLINE}, indent=1))
    for r in rows:
        print(r["country"], r["class"], r["min_own_share"], r["cell"], sep="\t")
    print("wrote", out)


if __name__ == "__main__":
    main()
