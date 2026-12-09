"""Frozen BMD-45 subset splits for E4 (user-approved 2026-12-09: ~3,400 images, fetched on Kaggle only).

BMD-45's train and val images are interleaved frames along one numbering (e.g. train 41.png, val 57.png),
so near-identical neighbouring frames sit on both sides of its official split. To keep our few-shot pool
and dev away from test, the number line is cut into blocks; each block goes wholly to test, dev or pool,
and images within GUARD numbers of a boundary between differently assigned blocks are dropped.
Test comes from labelled val images in test blocks (BMD-45's own test labels are withheld); dev and pool
come from train images in their blocks. Each part is then sub-sampled rarest class first
(dev_subset.choose). A DINOv2 near-duplicate audit of the fetched images follows on Kaggle (bmd45_fetch.py).

Run locally (needs only the annotation files; bmd45_fetch.ensure() fetches them):
    python src/bmd45_subset.py
Out: splits/bmd45/{fewshot_pool,dev,test}.txt (paths inside the HF repo), split_stats.csv, meta.json
"""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from dev_subset import choose

ROOT = Path(__file__).resolve().parent.parent
REVISION = "3e3f6a0b4834d282890c34986216c487914c5dff"  # iisc-aim/BMD-45 on Hugging Face
BLOCK, GUARD, SEED = 10_000, 300, 0
SHARES = {"test": 0.3, "dev": 0.1, "fewshot_pool": 0.6}
SIZES = {"test": (1500, 50), "dev": (400, 50), "fewshot_pool": (1500, 100)}  # (images, min instances per class)


def number(file_name):
    return int(re.search(r"(\d+)\.png$", file_name).group(1))


def assign_blocks(n_blocks, seed):
    """Block index -> part, with exact shares, shuffled with a fixed seed."""
    parts = [p for p, s in SHARES.items() for _ in range(round(s * n_blocks))]
    parts += ["fewshot_pool"] * (n_blocks - len(parts))
    random.Random(seed).shuffle(parts)
    return dict(enumerate(parts))


def near_boundary(n, part_of):
    """True if n lies within GUARD of a block boundary whose two blocks belong to different parts."""
    b, off = divmod(n, BLOCK)
    return (off < GUARD and part_of.get(b - 1, part_of[b]) != part_of[b]) or \
           (off >= BLOCK - GUARD and part_of.get(b + 1, part_of[b]) != part_of[b])


def main():
    from bmd45_fetch import ensure
    data = ensure()  # annotation files only
    img_classes, source = {}, {}
    for split, folder in (("train", "BMD-45-Train"), ("val", "BMD-45-Val")):
        j = json.loads((data / folder / "_annotations.coco.json").read_text())
        cat = {c["id"]: c["name"] for c in j["categories"]}
        per = defaultdict(Counter)
        for a in j["annotations"]:
            per[a["image_id"]][cat[a["category_id"]]] += 1
        for im in j["images"]:
            f = f"{folder}/{im['file_name']}"
            img_classes[f], source[f] = per[im["id"]], split
    n_blocks = max(number(f) for f in img_classes) // BLOCK + 1
    part_of = assign_blocks(n_blocks, SEED)
    eligible = defaultdict(dict)
    dropped = 0
    for f, c in img_classes.items():
        n = number(f)
        part = part_of[n // BLOCK]
        if near_boundary(n, part_of):
            dropped += 1
            continue
        if (part == "test") == (source[f] == "val") and c:  # test from val only; dev/pool from train only
            eligible[part][f] = c
    out = ROOT / "splits" / "bmd45"
    out.mkdir(parents=True, exist_ok=True)
    drop_file = out / "near_dup_drop.txt"
    drop = set(drop_file.read_text().splitlines()) if drop_file.exists() else set()
    chosen = {}
    for part, (n, min_inst) in SIZES.items():
        # Near-duplicates across parts found by the DINOv2 audit (bmd45_fetch.py, cos > 0.95) are removed afterwards,
        # without replacement, so every remaining image has been audited.
        chosen[part] = [f for f in choose(eligible[part], n, min_inst, SEED) if f not in drop]
        (out / f"{part}.txt").write_text("\n".join(chosen[part]) + "\n")
    # self-check: parts are disjoint and no two parts share a block
    blocks = {p: {number(f) // BLOCK for f in fs} for p, fs in chosen.items()}
    assert not (blocks["test"] & blocks["dev"]) and not (blocks["test"] & blocks["fewshot_pool"]) \
        and not (blocks["dev"] & blocks["fewshot_pool"]), "a block is shared between parts"
    classes = sorted({c for cs in img_classes.values() for c in cs})
    with open(out / "split_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", *SIZES])
        w.writerow(["(images)", *[len(chosen[p]) for p in SIZES]])
        for c in classes:
            w.writerow([c, *[sum(img_classes[f][c] for f in chosen[p]) for p in SIZES]])
    (out / "meta.json").write_text(json.dumps({
        "hf_dataset": "iisc-aim/BMD-45", "revision": REVISION, "block": BLOCK, "guard": GUARD, "seed": SEED,
        "shares": SHARES, "sizes": SIZES, "n_blocks": n_blocks, "dropped_near_boundary": dropped, "dropped_near_duplicates": len(drop),
        "eligible": {p: len(v) for p, v in eligible.items()}}, indent=1))
    print(open(out / "split_stats.csv").read())
    print("eligible:", {p: len(v) for p, v in eligible.items()}, "dropped near boundaries:", dropped)


if __name__ == "__main__":
    main()
