"""P2 writing kit: training-split crops for the P2 writers, and a checker for their files.

1. crops (Kaggle, dataset attached): saves up to N crops per class from the TRAIN split only,
   one crop per image, short side >= 48 px, no dark or near-duplicate crops, plus an empty template.json to fill in.
     python src/p2_kit.py crops --dataset rsud20k --out results/{run_id}
2. check (local): validates a filled template. Each description must be at most 14 CLIP tokens
   (OWLv2's limit, see docs/decisions.md) and must not contain the class's own name or aliases.
     python src/p2_kit.py check prompts/p2_drafts/<writer>.json

The v1 writers are two AI models, not people (docs/decisions.md, 2026-12-24); they work independently.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

MAX_TOKENS = 14
# Own-name words a description may not use (whole-word, case-insensitive). Keys are source labels.
ALIASES = {
    "person": ["person", "pedestrian"], "rickshaw": ["rickshaw"], "rickshaw van": ["rickshaw", "van"],
    "auto rickshaw": ["auto", "rickshaw", "cng", "tuk", "tuk-tuk", "baby taxi"], "truck": ["truck", "lorry"],
    "pickup truck": ["pickup", "pick-up"], "private car": ["car"], "motorcycle": ["motorcycle", "motorbike", "bike"],
    "bicycle": ["bicycle", "cycle", "bike"], "bus": ["bus"], "micro bus": ["microbus", "micro bus", "minibus"],
    "covered van": ["covered van"], "human hauler": ["human hauler", "hauler", "leguna", "tempo"],
    # BNVD-only classes (second kit, 2026-12-09)
    "Easybike": ["easybike", "easy bike", "rickshaw", "tomtom", "toto"], "Bhotbhoti": ["bhotbhoti", "nosimon", "korimon"],
    "PowerTiller": ["power tiller", "tiller", "tractor"], "ShoppingVan": ["shopping van", "van", "vendor cart", "hawker"],
    "Wheelbarrow": ["wheelbarrow", "handcart", "thela"],
}


DARK = 80      # mean grey level (0-255) below which a crop is skipped as too dark
DUP_COS = 0.78 # DINOv2 cosine at or above which crops count as near-copies; calibrated 2026-12-09: same-vehicle pairs scored 0.79-0.96, different vehicles up to 0.81


def crops(args):
    import torch
    from PIL import Image, ImageStat
    from transformers import AutoImageProcessor, AutoModel
    from yolo_data import find_root, load_yolo
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    root = find_root(args.dataset)
    coco = load_yolo(root, args.split)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    # Writers must not see dev/test images: a flat dataset (BNVD) is restricted to its fewshot_pool file.
    keep = set((Path(__file__).resolve().parent.parent / args.split_file).read_text().splitlines()) if args.split_file else None
    classes = set(args.classes.split(",")) if args.classes else None
    if classes:
        names = {cid: n for cid, n in names.items() if n in classes}
        assert len(names) == len(classes), f"unknown class in --classes: {classes - set(names.values())}"
    by_cls = defaultdict(list)
    for a in coco["annotations"]:
        if a["category_id"] not in names or (keep is not None and coco["images"][a["image_id"]]["file_name"] not in keep):
            continue
        if min(a["bbox"][2:]) >= 48:
            by_cls[a["category_id"]].append(a)
    rng = random.Random(args.seed)
    out = Path(args.out)
    kept_counts, sources = {}, {}
    for cid, anns in sorted(by_cls.items()):
        rng.shuffle(anns)
        d = out / "crops" / names[cid].replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        used, kept = set(), []  # kept: (crop, embedding, file_name)
        for a in anns:
            if a["image_id"] in used:
                continue
            used.add(a["image_id"])
            im = coco["images"][a["image_id"]]
            x, y, w, h = a["bbox"]
            pad = 0.1 * max(w, h)  # a little context around the object
            c = Image.open(root / im["file_name"]).convert("RGB").crop(
                (max(0, x - pad), max(0, y - pad), min(im["width"], x + w + pad), min(im["height"], y + h + pad)))
            if ImageStat.Stat(c.convert("L")).mean[0] < DARK:
                continue  # night crops show little but headlights
            with torch.no_grad():
                e = torch.nn.functional.normalize(model(**proc(images=c, return_tensors="pt")).last_hidden_state[0, 0], dim=0)
            if any(float(e @ k[1]) >= DUP_COS for k in kept):
                continue
            kept.append((c, e, im["file_name"]))
            if len(kept) == args.per_class or len(used) > 50 * args.per_class:
                break
        for i, (c, _, f) in enumerate(kept, 1):
            c.save(d / f"{i:02d}.jpg", quality=90)
            sources[f"{d.name}/{i:02d}.jpg"] = f
        kept_counts[names[cid]] = len(kept)
    template = {"writer": "YOUR NAME", "dataset": args.dataset, "descriptions": {n: "" for n in names.values()}}
    (out / "template.json").write_text(json.dumps(template, indent=1))
    (out / "crop_sources.json").write_text(json.dumps(sources, indent=1))  # which train image each crop came from
    print(kept_counts)


def check(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/owlv2-base-patch16-ensemble",
                                        revision="cfd3195ba4ea9592eec887ded089f4c08eff231d")
    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    bad = 0
    for cls, text in data["descriptions"].items():
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        hits = [w for w in ALIASES.get(cls, [cls]) if re.search(rf"\b{re.escape(w)}\b", text, re.I)]
        problems = (["empty"] if not text.strip() else []) + ([f"{n} tokens > {MAX_TOKENS}"] if n > MAX_TOKENS else []) \
            + ([f"uses its own name: {hits}"] if hits else [])
        bad += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {cls:14} {n:2} tok  {text!r} {'; '.join(problems)}")
    print(f"\n{bad} problem(s)" if bad else "\nall descriptions pass")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--dataset", required=True)
    c.add_argument("--split", default="train", help="\"\" for a flat dataset with no splits (BNVD)")
    c.add_argument("--split-file", default="", help="only images listed here (e.g. splits/bnvd/fewshot_pool.txt)")
    c.add_argument("--classes", default="", help="comma-separated source labels to include (default: all)")
    c.add_argument("--per-class", type=int, default=12)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    k = sub.add_parser("check")
    k.add_argument("file")
    a = ap.parse_args()
    crops(a) if a.cmd == "crops" else check(a)
