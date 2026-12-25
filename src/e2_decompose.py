"""E2: lexical gain, residual visual gap and lexical share per class and model, from saved E1 predictions (CPU).

  lexical gain  = AP(best name-free prompt: P2 opus/sonnet, P3, P7 k=1/k=5) - AP(P0)
  p2 gain       = mean AP of the two P2 writers - AP(P0)   (no "best of" selection, so no upward bias)
  residual gap  = AP(supervised) - AP(best zero-shot prompt of any kind)
  lexical share = lexical gain / (AP(supervised) - AP(P0))
P7 is the mean AP over its 3 exemplar seeds. CIs: 1,000 paired image resamples; "best" is re-picked inside
each resample. The supervised detector is scored on the same images as E1. OWLv2 cells whose text was cut at
14 tokens are flagged and never count as "best".
Run: python src/e2_decompose.py --e1 results/<e1 run> --sup results/<sup run> --out results/e2-<dataset>_<commit>
Out: ap.csv (every condition, with CI), decomposition.csv, meta.json
"""
import argparse
import csv
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import evaluate

ROOT = Path(__file__).resolve().parent.parent
NAME_FREE = ("P2.opus", "P2.sonnet", "P3", "P7.k1", "P7.k5")


def read(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def align(preds, gt_from, gt_to):
    """Move predictions from one image numbering to another by file name; images not in gt_to are dropped."""
    new = {i["file_name"]: i["id"] for i in gt_to["images"]}
    old = {i["id"]: i["file_name"] for i in gt_from["images"]}
    return [{**p, "image_id": new[old[p["image_id"]]]} for p in preds if old[p["image_id"]] in new]


def score(job):
    folder, sub, counts = job
    return Path(folder).name, sub, evaluate.boot_matrix(read(Path(folder) / "gt.json.gz"),
                                                      read(Path(folder) / f"predictions_{sub}.json.gz"), counts)


def ci(x):
    return [round(float(v), 2) for v in (x[0], *np.nanpercentile(x[1:], [2.5, 97.5]))]


def decompose(ap, sup, truncated=()):
    """ap: {condition: AP array}, sup: AP array. Returns one row of numbers for a class."""
    ok = {c: v for c, v in ap.items() if c not in truncated}
    free = [c for c in NAME_FREE if c in ok]
    p0, best = ap["P0"], np.max([ok[c] for c in free], 0)
    gain, gap = best - p0, sup - p0
    p2 = np.mean([ap["P2.opus"], ap["P2.sonnet"]], 0) - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(gap > 0, gain / gap, np.nan)
    row = {"AP_sup": sup, "AP_P0": p0, "AP_best_name_free": best, "lexical_gain": gain, "p2_gain": p2,
           "residual_gap": sup - np.max(list(ok.values()), 0), "lexical_share": share}
    out = {"best_name_free": max(free, key=lambda c: ok[c][0]), "best_any": max(ok, key=lambda c: ok[c][0])}
    for k, v in row.items():
        out[k], out[k + "_lo"], out[k + "_hi"] = ci(v)
    d = gain[1:]
    out["gain_p"] = round(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 4)
    return out


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True, nargs="+", help="the E1 run, then any extra runs on the same images")
    ap.add_argument("--sup", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    e1, out = Path(args.e1[0]), Path(args.out)
    runs = sorted(p.parent for d in args.e1 for p in Path(d).rglob("metrics.csv"))
    gt = read(runs[0] / "gt.json.gz")
    files = [i["file_name"] for i in gt["images"]]
    for r in runs:
        assert [i["file_name"] for i in read(r / "gt.json.gz")["images"]] == files, f"{r}: different images"
    rng = np.random.default_rng(0)
    counts = np.array([np.bincount(rng.integers(0, len(files), len(files)), minlength=len(files))
                       for _ in range(args.n_boot)])

    full = read(e1 / "gt_dev_full.json.gz")
    sup_preds = read(Path(args.sup) / "predictions_dev.json.gz")
    saved = {r["class"]: float(r["AP"]) for r in csv.DictReader(open(Path(args.sup) / "metrics.csv", encoding="utf-8"))}
    again = evaluate.per_class_ap(full, sup_preds)  # proves the image numbering lines up
    assert all(abs(again[c] - v) < 0.01 for c, v in saved.items()), "supervised predictions do not align"
    sup = evaluate.boot_matrix(gt, align(sup_preds, full, gt), counts)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/owlv2-base-patch16-ensemble",
                                        revision="cfd3195ba4ea9592eec887ded089f4c08eff231d")
    meta, jobs = {}, []
    for r in runs:
        for row in csv.DictReader(open(r / "metrics.csv", encoding="utf-8")):
            meta[(row["model"], row["mode"], row["condition"], row["class"])] = row
        jobs += [(str(r), p.name[len("predictions_"):-len(".json.gz")], counts) for p in r.glob("predictions_*.json.gz")]
    scores = {}
    where = {str(r): next(csv.DictReader(open(r / "metrics.csv", encoding="utf-8"))) for r in runs}
    with ProcessPoolExecutor(args.workers) as ex:
        for (folder, sub, _), (_, _, res) in zip(jobs, ex.map(score, jobs)):
            for c, v in res.items():
                scores[(where[folder]["model"], where[folder]["mode"], sub, c)] = v
    ap_rows, table, cut = [], {}, {}
    for (model, mode, sub, c), row in sorted(meta.items()):
        v = scores[(model, mode, row["same_as"] or sub, c)]
        assert abs(v[0] - float(row["AP"])) < 0.01, (model, mode, sub, c, v[0], row["AP"])
        trunc = model == "owlv2" and sub[:2] != "P7" and len(tok(row["prompt"], add_special_tokens=False)["input_ids"]) > 14
        a, lo, hi = ci(v)
        ap_rows.append({"model": model, "mode": mode, "condition": sub, "class": c, "n_gt": row["n_gt"], "AP": a,
                        "ci_lo": lo, "ci_hi": hi, "truncated": int(trunc), "prompt": row["prompt"]})
        table.setdefault((model, mode, c), {})[sub] = v
        if trunc:
            cut.setdefault((model, mode, c), []).append(sub)
    rows = []
    for (model, mode, c), subs in table.items():
        for k in ("k1", "k5"):
            seeds = [subs.pop(s) for s in [s for s in subs if s.startswith(f"P7.{k}.")]]
            if seeds:
                subs[f"P7.{k}"] = np.mean(seeds, 0)
        n = meta[(model, mode, "P0", c)]["n_gt"]
        rows.append({"model": model, "mode": mode, "class": c, "n_gt": n,
                     **decompose(subs, sup[c], cut.get((model, mode, c), []))})
    out.mkdir(parents=True, exist_ok=True)
    write(out / "ap.csv", ap_rows)
    write(out / "decomposition.csv", rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "meta.json").write_text(json.dumps({**vars(args), "n_images": len(files), "commit": commit}, indent=1))
    print(f"{len(ap_rows)} AP cells, {len(rows)} decomposition rows -> {out}")


if __name__ == "__main__":
    main()
