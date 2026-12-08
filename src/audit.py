"""Data audit for one YOLO-format dataset: counts, label sanity checks, near-duplicate images.

Near-duplicates: DINOv2 CLS embeddings, cosine similarity > 0.95 (CLAUDE.md §4), counted
within each split and across splits (a cross-split duplicate leaks test images into training).

Run (Kaggle, dataset attached):
  python src/audit.py --dataset rsud20k --splits train,val,test --out results/{run_id}
Out: class_counts.csv, label_checks.csv, near_duplicates.csv (pairs), summary.json
"""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from yolo_data import find_root, load_yolo, split_dirs

DINO = ("facebook/dinov2-base", None)  # revision recorded in summary.json at run time


def label_checks(coco, root, split):
    """Counts of suspicious labels. These are flags for inspection, not proven errors."""
    n = Counter()
    seen = Counter()
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        im = coco["images"][a["image_id"]]
        if w <= 1 or h <= 1:
            n["degenerate_box (<=1px)"] += 1
        if x < -1 or y < -1 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
            n["out_of_bounds"] += 1
        if a["category_id"] >= len(coco["categories"]):
            n["unknown_class_id"] += 1
        seen[(a["image_id"], a["category_id"], *[round(v) for v in a["bbox"]])] += 1
    n["exact_duplicate_box"] = sum(c - 1 for c in seen.values() if c > 1)
    labs = {p.stem for p in split_dirs(Path(root), split)[1].glob("*.txt")}
    n["image_without_label_file"] = sum(Path(i["file_name"]).stem not in labs for i in coco["images"])
    n["malformed_label_line"] = sum(len(l.split()) != 5 for p in split_dirs(Path(root), split)[1].glob("*.txt")
                                    for l in p.read_text().splitlines() if l.strip())
    return n


@torch.no_grad()
def embed(paths, batch=64):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO[0])
    model = AutoModel.from_pretrained(DINO[0]).cuda().eval().half()
    out = []
    for i in range(0, len(paths), batch):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].cuda().half()
        e = model(pixel_values=x).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        if i % (batch * 50) == 0:
            print(f"embedded {i}/{len(paths)}", flush=True)
    return torch.cat(out)


def near_dup_pairs(emb, thr=0.95, chunk=2048):
    e = emb.cuda()
    pairs = []
    for i in range(0, len(e), chunk):
        s = e[i:i + chunk] @ e.T
        r, c = torch.nonzero(s > thr, as_tuple=True)
        keep = c > r + i  # upper triangle only, no self-pairs
        for a, b in zip((r[keep] + i).tolist(), c[keep].tolist()):
            pairs.append((a, b, round(s[a - i, b].item(), 4)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", default="train,val,test", help="use \"\" for a flat dataset with no splits (BNVD)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = find_root(args.dataset)

    counts, checks, all_paths, owner = [], [], [], []
    summary = {"dataset": args.dataset, "root": str(root), "splits": {}}
    for split in args.splits.split(",") if args.splits else [""]:
        coco = load_yolo(root, split)
        names = {c["id"]: c["name"] for c in coco["categories"]}
        inst = Counter(a["category_id"] for a in coco["annotations"])
        imgs = Counter()
        for cid, iid in {(a["category_id"], a["image_id"]) for a in coco["annotations"]}:
            imgs[cid] += 1
        for cid, name in names.items():
            counts.append({"split": split, "class": name, "instances": inst[cid], "images": imgs[cid]})
        for k, v in label_checks(coco, root, split).items():
            checks.append({"split": split, "check": k, "count": v})
        summary["splits"][split] = {"images": len(coco["images"]), "instances": len(coco["annotations"])}
        all_paths += [str(root / i["file_name"]) for i in coco["images"]]
        owner += [(split, i["file_name"]) for i in coco["images"]]
        print(split, summary["splits"][split], flush=True)

    for name, rows in [("class_counts", counts), ("label_checks", checks)]:
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    pairs = near_dup_pairs(embed(all_paths))
    with open(out / "near_duplicates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split_a", "file_a", "split_b", "file_b", "cosine"])
        for a, b, s in pairs:
            w.writerow([*owner[a], *owner[b], s])
    dup = Counter("within_" + owner[a][0] if owner[a][0] == owner[b][0] else f"cross_{owner[a][0]}_{owner[b][0]}"
                  for a, b, _ in pairs)
    from huggingface_hub import model_info
    summary.update({"near_duplicate_pairs_cos_gt_0.95": dict(dup), "dinov2": DINO[0],
                    "dinov2_revision": model_info(DINO[0]).sha, "commit": _commit()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _commit():
    p = Path(__file__).resolve().parent.parent / "COMMIT"
    if p.exists():
        return p.read_text().strip()
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
