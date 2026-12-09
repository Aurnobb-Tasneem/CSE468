"""One image per near-duplicate group (pairs from audit.py), for few-shot sampling and supervised training
on redundant splits (RSUD20K train is ~58% near-copies). Representative = the group's image with the most
boxes, ties broken by file name, so the choice is deterministic and keeps label-rich frames.

Run (Kaggle CPU): python src/dedup_list.py --dataset rsud20k --split train \
    --dups results/<audit_run>/near_duplicates.csv.gz --out results/{run_id}
Out: dedup.txt (file paths relative to the dataset root), meta.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from make_splits import groups_from_pairs


def representatives(groups, n_boxes):
    return sorted(max(g, key=lambda f: (n_boxes.get(f, 0), [-ord(ch) for ch in f])) for g in groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--dups", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import pandas as pd
    from yolo_data import find_root, load_yolo
    coco = load_yolo(find_root(args.dataset), args.split)
    files = [im["file_name"] for im in coco["images"]]
    per_img = Counter(a["image_id"] for a in coco["annotations"])
    n_boxes = {im["file_name"]: per_img[im["id"]] for im in coco["images"]}
    p = pd.read_csv(args.dups)
    p = p[(p.split_a == args.split) & (p.split_b == args.split)]
    keep = representatives(groups_from_pairs(files, zip(p.file_a, p.file_b)), n_boxes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dedup.txt").write_text("\n".join(keep) + "\n")
    commit = Path(__file__).resolve().parent.parent / "COMMIT"
    (out / "meta.json").write_text(json.dumps({**vars(args), "n_images": len(files), "n_kept": len(keep),
                                               "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))
    print(len(files), "->", len(keep))


if __name__ == "__main__":
    main()
