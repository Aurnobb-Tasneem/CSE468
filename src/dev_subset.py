"""Frozen dev subset for E1/E2 development (user-approved 2026-12-09, docs/e1_budget.md option 1).

Picks N images from a dev split: first, rarest class first, random images containing that class are
added until it has min(MIN_INST, all its dev instances); then random images fill up to N. Fixed seed.

Run (Kaggle CPU): python src/dev_subset.py --dataset rsud20k --split val --out results/{run_id}/rsud20k
                  python src/dev_subset.py --dataset poribohon --split train,valid,test \
                      --split-file splits/poribohon/dev.txt --out ...
Out: dev_subset.txt (file paths relative to the dataset root), stats.csv (instances per class: full dev vs subset)
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MIN_INST = 50


def choose(img_classes, n, min_inst, seed):
    """img_classes: {file: Counter(class -> instances)}. Returns the sorted list of chosen files."""
    rng = random.Random(seed)
    files = sorted(img_classes)
    rng.shuffle(files)
    total = Counter()
    for c in img_classes.values():
        total.update(c)
    chosen, have = set(), Counter()
    for cls in sorted(total, key=lambda c: (total[c], c)):  # rarest first
        for f in files:
            if have[cls] >= min(min_inst, total[cls]):
                break
            if f not in chosen and img_classes[f][cls]:
                chosen.add(f)
                have.update(img_classes[f])
    for f in files:
        if len(chosen) >= n:
            break
        chosen.add(f)
    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--split-file", default="")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from e1_prompts import load_shared
    _, gt, shared, status = load_shared(args.dataset, args.split, args.split_file)
    by_img = defaultdict(Counter)
    for a in gt["annotations"]:
        by_img[a["image_id"]][shared[a["category_id"]]] += 1
    img_classes = {im["file_name"]: by_img[im["id"]] for im in gt["images"]}
    sub = choose(img_classes, args.n, MIN_INST, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_subset.txt").write_text("\n".join(sub) + "\n")
    full, part = Counter(), Counter()
    for f, c in img_classes.items():
        full.update(c)
        if f in set(sub):
            part.update(c)
    with open(out / "stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "dev_full", "dev_subset"])
        w.writerow(["(images)", len(img_classes), len(sub)])
        for c in sorted(full):
            w.writerow([c, full[c], part[c]])
    commit = Path(__file__).resolve().parent.parent / "COMMIT"
    (out / "meta.json").write_text(json.dumps({**vars(args), "min_inst": MIN_INST, "label_map_status": status,
                                               "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))
    print(open(out / "stats.csv").read())


if __name__ == "__main__":
    main()
