"""Group-aware, class-stratified splits for datasets without usable official splits (BNVD, Poribohon-BD).

Near-duplicate images (pairs from audit.py's near_duplicates.csv.gz) are joined into groups
(single-linkage), and whole groups are assigned to fewshot_pool / dev / test, so no near-copy
spans two splits. Groups are placed rarest-class first, each into the split that is furthest
below its target share for the classes the group contains (simple iterative stratification).

Run (Kaggle CPU, dataset + audit file attached via push.py --include):
  python src/make_splits.py --dataset poribohon --source-splits train,valid,test \
      --dups results/<audit_run>/near_duplicates.csv.gz --drop bicycle --out results/{run_id}
Out: <out>/splits/{fewshot_pool,dev,test}.txt (file paths relative to the dataset root),
     split_stats.csv (instances per class per split), meta.json
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("fewshot_pool", "dev", "test")


def groups_from_pairs(files, pairs):
    parent = {f: f for f in files}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for f in files:
        groups[find(f)].append(f)
    return list(groups.values())


def assign(groups, img_classes, ratios, seed):
    """img_classes: file -> Counter(class -> instances). Returns file -> split."""
    rng = random.Random(seed)
    total = Counter()
    for c in img_classes.values():
        total.update(c)
    n_img = sum(len(g) for g in groups)
    target = {s: {c: total[c] * r for c in total} for s, r in zip(SPLITS, ratios)}
    target_img = {s: n_img * r for s, r in zip(SPLITS, ratios)}
    cur = {s: Counter() for s in SPLITS}
    cur_img = Counter()
    gc = [sum((img_classes[f] for f in g), Counter()) for g in groups]
    order = list(range(len(groups)))
    rng.shuffle(order)  # random tie-breaking, then rarest class first
    order.sort(key=lambda i: min((total[c] for c in gc[i]), default=float("inf")))
    out = {}
    for i in order:
        def need(s):
            if gc[i]:
                return sum(k * (target[s][c] - cur[s][c]) / max(target[s][c], 1e-9) for c, k in gc[i].items())
            return (target_img[s] - cur_img[s]) / max(target_img[s], 1e-9)  # unlabelled images: balance counts
        s = max(SPLITS, key=need)
        cur[s].update(gc[i])
        cur_img[s] += len(groups[i])
        for f in groups[i]:
            out[f] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source-splits", default="", help='official splits to pool; "" for a flat dataset')
    ap.add_argument("--dups", required=True, help="near_duplicates.csv(.gz) from audit.py")
    ap.add_argument("--drop", default="", help="comma-separated class names to drop")
    ap.add_argument("--ratios", default="0.6,0.2,0.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import pandas as pd
    from yolo_data import find_root, load_yolo

    root = find_root(args.dataset)
    drop = {d.strip().lower() for d in args.drop.split(",") if d.strip()}
    img_classes = {}
    for split in (args.source_splits.split(",") if args.source_splits else [""]):
        coco = load_yolo(root, split)
        names = {c["id"]: c["name"] for c in coco["categories"]}
        by_img = defaultdict(Counter)
        for a in coco["annotations"]:
            n = names.get(a["category_id"], f"unknown_{a['category_id']}")
            if n.lower() not in drop:
                by_img[a["image_id"]][n] += 1
        for im in coco["images"]:
            img_classes[im["file_name"]] = by_img[im["id"]]
    pairs = pd.read_csv(args.dups)
    groups = groups_from_pairs(list(img_classes), zip(pairs.file_a, pairs.file_b))
    split_of = assign(groups, img_classes, [float(r) for r in args.ratios.split(",")], args.seed)

    out = Path(args.out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        (out / "splits" / f"{s}.txt").write_text("\n".join(sorted(f for f, v in split_of.items() if v == s)) + "\n")
    stats = defaultdict(Counter)
    for f, s in split_of.items():
        stats[s].update(img_classes[f])
    classes = sorted(set().union(*stats.values()))
    with open(out / "split_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", *SPLITS])
        w.writerow(["(images)", *[sum(v == s for v in split_of.values()) for s in SPLITS]])
        for c in classes:
            w.writerow([c, *[stats[s][c] for s in SPLITS]])
    assert all(len({split_of[f] for f in g}) == 1 for g in groups), "a near-duplicate group spans two splits"
    commit = Path(__file__).resolve().parent.parent / "COMMIT"
    (out / "meta.json").write_text(json.dumps({**vars(args), "n_images": len(split_of), "n_groups": len(groups),
                                               "dropped": sorted(drop), "commit": commit.read_text().strip()
                                               if commit.exists() else ""}, indent=1))
    print(open(out / "split_stats.csv").read())


if __name__ == "__main__":
    main()
