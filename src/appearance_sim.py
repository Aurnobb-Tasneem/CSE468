"""Appearance-familiarity proxy: how close regional class crops are to the nearest COCO class.

v2 (2026-12-09, after v1 proved unreliable): adds a kNN score (mean cosine to the K most similar
individual COCO crops, any class) and the majority COCO class among them; --min-side applies to
COCO and regional crops alike (size matching); a relative score subtracts the same dataset's mean
for its familiar-appearance anchors (car, motorcycle, bicycle), which absorbs camera/blur domain shift.
v1 columns (mean_max_cos to class prototypes) are kept for comparison.

For every COCO class, a prototype is the mean normalized image embedding of up to 50 val2017
crops. For every regional class (training split only), each crop is compared to all prototypes.
Reported per regional class: mean max-cosine to any COCO prototype, the most frequent nearest
COCO class, and how often it wins. Two embedding spaces (DINOv2, CLIP) so the conclusion does
not rest on one model. A low max-similarity = unfamiliar appearance.

Run (Kaggle GPU, dataset attached):  python src/appearance_sim.py --dataset rsud20k --out results/{run_id}
Out: appearance_sim.csv, meta.json
"""
import argparse
import csv
import io
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image

from yolo_data import find_root, load_yolo

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"
ENCODERS = {"dinov2": "facebook/dinov2-base", "clip": "openai/clip-vit-base-patch32"}
MIN_SIDE = 48  # v1 default; v2 runs pass --min-side 96
KNN = 10
ANCHORS = {"car", "private car", "motorcycle", "motorbike", "bike", "bicycle",  # familiar-appearance anchors
           "hatchback", "sedan", "suv", "muv", "two-wheeler"}  # BMD-45 names for the same anchors


def crop(img, bbox, W, H):
    x, y, w, h = bbox
    pad = 0.1 * max(w, h)
    return img.crop((max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)))


def sample(anns_by_cls, k, rng):
    """Up to k annotations per class, at most one per image, short side >= MIN_SIDE."""
    out = {}
    for c, anns in sorted(anns_by_cls.items()):
        anns = [a for a in anns if min(a["bbox"][2:]) >= MIN_SIDE]
        rng.shuffle(anns)
        seen, pick = set(), []
        for a in anns:
            if a["image_id"] not in seen:
                seen.add(a["image_id"]); pick.append(a)
            if len(pick) == k:
                break
        out[c] = pick
    return out


def coco_crops(k, rng):
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ANN_URL).read()))
    gt = json.loads(z.read("annotations/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in gt["categories"]}
    by = defaultdict(list)
    for a in gt["annotations"]:
        if not a["iscrowd"]:
            by[a["category_id"]].append(a)
    picks = sample(by, k, rng)
    ids = sorted({a["image_id"] for v in picks.values() for a in v})
    with ThreadPoolExecutor(16) as ex:
        imgs = dict(zip(ids, ex.map(lambda i: Image.open(io.BytesIO(urllib.request.urlopen(IMG_URL.format(i)).read())).convert("RGB"), ids)))
    return {names[c]: [crop(imgs[a["image_id"]], a["bbox"], *imgs[a["image_id"]].size) for a in v] for c, v in picks.items()}


def regional_crops(dataset, k, rng, split="train", split_file=""):
    keep = set(Path(split_file).read_text().splitlines()) if split_file else None
    if dataset == "bmd45":  # fetched from Hugging Face (Kaggle only), not a Kaggle dataset
        from bmd45_fetch import ensure, load_bmd45
        root = ensure(sorted(keep))
        coco = load_bmd45(root, split)
    else:
        root = find_root(dataset)
        coco = load_yolo(root, split)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by = defaultdict(list)
    for a in coco["annotations"]:
        if keep is None or coco["images"][a["image_id"]]["file_name"] in keep:
            by[a["category_id"]].append(a)
    out = {}
    for c, v in sample(by, k, rng).items():
        out[names[c]] = []
        for a in v:
            im = coco["images"][a["image_id"]]
            out[names[c]].append(crop(Image.open(root / im["file_name"]).convert("RGB"), a["bbox"], im["width"], im["height"]))
    return out


@torch.no_grad()
def embed(name, crops_by_cls):
    from transformers import AutoImageProcessor, AutoModel, CLIPModel
    repo = ENCODERS[name]
    proc = AutoImageProcessor.from_pretrained(repo)
    model = (CLIPModel if name == "clip" else AutoModel).from_pretrained(repo).cuda().eval()
    out = {}
    for c, crops in crops_by_cls.items():
        es = []
        for i in range(0, len(crops), 64):
            x = proc(images=crops[i:i + 64], return_tensors="pt")["pixel_values"].cuda()
            e = model.get_image_features(pixel_values=x) if name == "clip" else model(pixel_values=x).last_hidden_state[:, 0]
            e = e if torch.is_tensor(e) else e.pooler_output  # transformers versions differ here
            es.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        out[c] = torch.cat(es)
    return out


def main():
    global MIN_SIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--k-coco", type=int, default=50)
    ap.add_argument("--k-regional", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", help='"" for a flat dataset (BNVD)')
    ap.add_argument("--split-file", default="", help="keep only these images (e.g. splits/bnvd/fewshot_pool.txt)")
    ap.add_argument("--min-side", type=int, default=MIN_SIDE)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    MIN_SIDE = args.min_side
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    coco = coco_crops(args.k_coco, rng)
    reg = regional_crops(args.dataset, args.k_regional, rng, args.split, args.split_file)
    print("crops:", {c: len(v) for c, v in reg.items()}, flush=True)

    rows = []
    for enc in ENCODERS:
        ce, re_ = embed(enc, coco), embed(enc, reg)
        cnames = list(ce)
        cnames = [c for c in cnames if len(ce[c])]
        protos = torch.nn.functional.normalize(torch.stack([ce[c].mean(0) for c in cnames]), dim=-1)
        bank = torch.cat([ce[c] for c in cnames])  # every individual COCO crop
        bank_cls = [c for c in cnames for _ in range(len(ce[c]))]
        enc_rows = []
        for c, e in re_.items():
            if len(e) == 0:
                continue
            sims = e @ protos.T
            best, idx = sims.max(1)
            nearest = Counter(cnames[i] for i in idx.tolist()).most_common(1)[0]
            top, tidx = (e @ bank.T).topk(KNN, dim=1)
            knn_votes = Counter(Counter(bank_cls[j] for j in row).most_common(1)[0][0] for row in tidx.tolist())
            knn_near = knn_votes.most_common(1)[0]
            enc_rows.append({"encoder": enc, "class": c, "n_crops": len(e), "min_side": MIN_SIDE,
                             "mean_max_cos": round(best.mean().item(), 4),
                             "std_max_cos": round(best.std().item(), 4) if len(e) > 1 else 0.0,
                             "nearest_coco": nearest[0], "nearest_share": round(nearest[1] / len(e), 3),
                             "knn_cos": round(top.mean().item(), 4), "knn_nearest": knn_near[0],
                             "knn_share": round(knn_near[1] / len(e), 3)})
        anchor = [r["knn_cos"] for r in enc_rows if r["class"].lower() in ANCHORS]
        base = sum(anchor) / len(anchor) if anchor else float("nan")
        for r in enc_rows:
            r["knn_rel"] = round(r["knn_cos"] - base, 4)  # < 0: less COCO-like than this dataset's anchors
            print(r, flush=True)
        rows += enc_rows
    with open(out / "appearance_sim.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    from huggingface_hub import model_info
    commit = Path(__file__).resolve().parent.parent / "COMMIT"
    (out / "meta.json").write_text(json.dumps({
        "script": "src/appearance_sim.py", "args": vars(args), "min_side": MIN_SIDE, "knn": KNN,
        "anchors": sorted(ANCHORS),
        "encoders": {k: [v, model_info(v).sha] for k, v in ENCODERS.items()},
        "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))


if __name__ == "__main__":
    main()
