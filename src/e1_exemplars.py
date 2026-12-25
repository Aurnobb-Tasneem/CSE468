"""E1 condition P7: detection from k image exemplars (OWLv2 image-guided or YOLOE visual prompts), in single and full-vocabulary mode.

Exemplars are tight ground-truth crops from the few-shot pool only (never dev or test): per class and seed,
5 crops from 5 different images, short side >= 64 px. k=1 uses the first crop, k=5 all five.
Both models get the same exemplar boxes. OWLv2 sees the crop; YOLOE sees the whole image plus the box, as designed.
Run (Kaggle, dataset attached):
  python src/e1_exemplars.py --dataset rsud20k --split val --split-file splits/rsud20k/dev_subset.txt \
      --pool-split train --pool-file splits/rsud20k/train_dedup.txt --out results/{run_id}/owlv2_p7
Out: <mode>/metrics.csv and predictions like e1_prompts.py (conditions P7.k<k>.s<seed>), exemplars.json, meta.json
"""
import argparse
import json
import random
import time
from pathlib import Path

from PIL import Image

from e1_prompts import ROOT, load_shared, save_condition, write_metrics

KS, SEEDS, MIN_SIDE = (1, 5), (0, 1, 2), 64


def pick(pool, shared, seed, k=max(KS)):
    """{class: [(file_name, bbox)]}: k boxes per class from k different images, fixed seed."""
    out = {}
    for ci, c in enumerate(shared):
        anns = [a for a in pool["annotations"] if a["category_id"] == ci and min(a["bbox"][2:]) >= MIN_SIDE]
        random.Random(f"{seed}-{c}").shuffle(anns)
        by_image = {}
        for a in anns:
            by_image.setdefault(a["image_id"], a)
        chosen = list(by_image.values())[:k]
        assert len(chosen) == k, f"{c}: only {len(chosen)} exemplar images"
        out[c] = [(pool["images"][a["image_id"]]["file_name"], a["bbox"]) for a in chosen]
    return out


def detections(det, model, root, gt, class_embeds):
    """Yield (image, mode, (boxes, scores, class indices)) for both modes over all images."""
    def load(im):
        return Image.open(root / im["file_name"]).convert("RGB")

    if model == "owlv2":  # one pass gives both modes
        for im in gt["images"]:
            for m, res in zip(("single", "full"), det.predict_queries(load(im), class_embeds)):
                yield im, m, res
        return
    # YOLOE suppresses overlaps across classes, so single-class mode needs one pass per class (as in e1_prompts.py).
    for j, e in enumerate(class_embeds):
        det.set_exemplars([e])
        for im in gt["images"]:
            b, s, l = det.detect(load(im))
            yield im, "single", (b, s, l + j)
    det.set_exemplars(class_embeds)
    for im in gt["images"]:
        yield im, "full", det.detect(load(im))


def main():
    ap = argparse.ArgumentParser()
    for a in ("--dataset", "--split", "--split-file", "--pool-split", "--pool-file", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--model", choices=["owlv2", "yoloe"], default="owlv2")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=0)
    ap.add_argument("--data-base", default="/kaggle/input")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()
    import models
    models.set_fp16(args.fp16)
    root, gt, shared, map_status = load_shared(args.dataset, args.split, args.split_file, args.data_base, args.max_images)
    _, pool, pool_shared, _ = load_shared(args.dataset, args.pool_split, args.pool_file, args.data_base)
    assert pool_shared == shared
    assert not {i["file_name"] for i in gt["images"]} & {i["file_name"] for i in pool["images"]}, "pool overlaps eval"
    det = models.load(args.model)
    out, t0 = Path(args.out), time.time()
    rows, chosen = {"single": [], "full": []}, {}
    for m in rows:
        (out / m).mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        chosen[seed] = pick(pool, shared, seed)
        embeds = {}
        for c, ex in chosen[seed].items():
            pairs = [(Image.open(root / f).convert("RGB"), (x, y, x + w, y + h)) for f, (x, y, w, h) in ex]
            embeds[c] = det.embed_exemplars(pairs if args.model == "yoloe" else [im.crop(b) for im, b in pairs])
        for k in KS:
            preds = {"single": [], "full": []}
            for im, m, (b, s, l) in detections(det, args.model, root, gt, [embeds[c][:, :k] for c in shared]):
                preds[m] += [{"image_id": im["id"], "category_id": int(c), "score": float(sc),
                              "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]}
                             for (x1, y1, x2, y2), sc, c in zip(b, s, l)]
            for m in preds:
                rows[m] += save_condition(out / m, args, args.model, m, f"P7.k{k}.s{seed}", gt, shared, preds[m],
                                          {c: f"{k} exemplar(s)" for c in shared})
            print(f"P7 k={k} seed={seed}: done at {time.time() - t0:.0f}s", flush=True)
    for m in rows:
        write_metrics(out / m, rows[m])
    (out / "exemplars.json").write_text(json.dumps(chosen, indent=1))
    commit = ROOT / "COMMIT"
    (out / "meta.json").write_text(json.dumps({
        **vars(args), "n_images": len(gt["images"]), "checkpoint": models.CHECKPOINTS[args.model],
        "label_map_status": map_status, "seconds": round(time.time() - t0),
        "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))


if __name__ == "__main__":
    main()
