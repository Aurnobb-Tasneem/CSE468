"""P2 writing kit: training-split crops for the human writers, and a checker for their files.

1. crops (Kaggle, dataset attached): saves up to N crops per class from the TRAIN split only,
   one crop per image, short side >= 48 px, plus an empty template.json to fill in.
     python src/p2_kit.py crops --dataset rsud20k --out results/{run_id}
2. check (local): validates a filled template. Each description must be at most 14 CLIP tokens
   (OWLv2's limit, see docs/decisions.md) and must not contain the class's own name or aliases.
     python src/p2_kit.py check prompts/p2_drafts/<writer>.json

Writers work independently and do not share drafts until all three are submitted.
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
}


def crops(args):
    from PIL import Image
    from yolo_data import find_root, load_yolo
    root = find_root(args.dataset)
    coco = load_yolo(root, "train")
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_cls = defaultdict(list)
    for a in coco["annotations"]:
        if min(a["bbox"][2:]) >= 48:
            by_cls[a["category_id"]].append(a)
    rng = random.Random(args.seed)
    out = Path(args.out)
    for cid, anns in sorted(by_cls.items()):
        rng.shuffle(anns)
        used, d = set(), out / "crops" / names[cid].replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        for a in anns:
            if a["image_id"] in used:
                continue
            used.add(a["image_id"])
            im = coco["images"][a["image_id"]]
            x, y, w, h = a["bbox"]
            pad = 0.1 * max(w, h)  # a little context around the object
            Image.open(root / im["file_name"]).convert("RGB").crop(
                (max(0, x - pad), max(0, y - pad), min(im["width"], x + w + pad), min(im["height"], y + h + pad))
            ).save(d / f"{len(used):02d}.jpg", quality=90)
            if len(used) == args.per_class:
                break
    template = {"writer": "YOUR NAME", "dataset": args.dataset, "descriptions": {n: "" for n in names.values()}}
    (out / "template.json").write_text(json.dumps(template, indent=1))
    print({names[c]: min(len(v), args.per_class) for c, v in by_cls.items()})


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
    c.add_argument("--per-class", type=int, default=12)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    k = sub.add_parser("check")
    k.add_argument("file")
    a = ap.parse_args()
    crops(a) if a.cmd == "crops" else check(a)
