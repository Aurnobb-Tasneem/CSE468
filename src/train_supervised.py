"""Supervised upper bound: fine-tune an Ultralytics detector on the training images, then score it on
dev with the SAME ground truth builder and evaluator as E1 (per-class AP + bootstrap CIs), so the
"gap to close" per class is directly comparable with the zero-shot numbers.

Run (Kaggle GPU; ask the user first if the estimate is over 2 GPU-hours):
  python src/train_supervised.py --dataset rsud20k --train-split train --dev-split val \
      --weights yolo11m.pt --epochs 50 --out results/{run_id}
  # our splits: --train-split "" --train-file splits/bnvd/fewshot_pool.txt --dev-split "" --dev-file splits/bnvd/dev.txt
Training uses the dataset's own labels; predictions are mapped to shared classes for scoring.
Out: predictions_dev.json.gz, metrics.csv, ultralytics_val.csv (cross-check), train/ (Ultralytics results.csv, args.yaml, weights/best.pt and last.pt), meta.json
"""
import argparse
import csv
import gzip
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def image_list(root, split, split_file):
    """Absolute image paths for an official split, optionally filtered by a frozen split file."""
    from yolo_data import load_yolo
    files = [im["file_name"] for sp in (split.split(",") if split else [""]) for im in load_yolo(root, sp)["images"]]
    if split_file:
        keep = set((ROOT / split_file).read_text().splitlines())
        files = [f for f in files if f in keep]
    return [str(root / f) for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--train-file", default="")
    ap.add_argument("--dev-split", required=True)
    ap.add_argument("--dev-file", default="")
    ap.add_argument("--weights", default="yolo11m.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=0, help="smoke test only")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--data-base", default="/kaggle/input")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import yaml
    from PIL import Image
    from ultralytics import YOLO
    import evaluate
    from e1_prompts import load_shared
    from yolo_data import class_names, find_root

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _, gt, shared, map_status = load_shared(args.dataset, args.dev_split, args.dev_file, args.data_base,
                                            args.max_images)
    if args.dataset == "bmd45":  # COCO from Hugging Face: fetch the train images and write YOLO labels for Ultralytics
        from bmd45_fetch import ensure, write_yolo_labels
        train_files = (ROOT / args.train_file).read_text().splitlines()
        root = ensure(train_files)
        names = write_yolo_labels(root, train_files + [im["file_name"] for im in gt["images"]])
        train = [str(root / f) for f in train_files]
    else:
        root = find_root(args.dataset, args.data_base)
        names = class_names(root)
        train = image_list(root, args.train_split, args.train_file)
    if args.max_images:
        train = train[:args.max_images]
    work = out / "work"
    work.mkdir(exist_ok=True)
    (work / "train.txt").write_text("\n".join(train) + "\n")
    (work / "dev.txt").write_text("\n".join(str(root / im["file_name"]) for im in gt["images"]) + "\n")
    (work / "data.yaml").write_text(yaml.safe_dump({"train": str(work / "train.txt"), "val": str(work / "dev.txt"),
                                                    "names": dict(enumerate(names))}))
    t0 = time.time()
    model = YOLO(args.weights)
    model.train(data=str(work / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                seed=args.seed, deterministic=True, project=str(work), name="train", exist_ok=True, verbose=False)
    train_s = time.time() - t0
    best = YOLO(str(work / "train/weights/best.pt"))
    # Cross-check: Ultralytics' own per-class mAP50-95 on the same dev images. Its interpolation differs
    # slightly from COCO's, so the numbers should be close to ours, not identical; a big gap means a bug.
    val = best.val(data=str(work / "data.yaml"), imgsz=args.imgsz, batch=args.batch, conf=0.001, verbose=False,
                   project=str(work), name="val", exist_ok=True, plots=False)
    with open(out / "ultralytics_val.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "mAP50_95_x100"])
        for k in val.box.ap_class_index.tolist():
            w.writerow([names[k], round(100 * float(val.box.maps[k]), 3)])

    lmap = {k: v.rstrip("?") for k, v in
            json.loads((ROOT / "configs/label_map.json").read_text(encoding="utf-8"))[args.dataset].items()}
    cid = {c: i for i, c in enumerate(shared)}
    preds = []
    for im in gt["images"]:
        r = best.predict(Image.open(root / im["file_name"]).convert("RGB"), conf=0.001, max_det=300,
                         imgsz=args.imgsz, verbose=False)[0]
        for (x1, y1, x2, y2), sc, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            if names[int(k)] in lmap:
                preds.append({"image_id": im["id"], "category_id": cid[lmap[names[int(k)]]], "score": sc,
                              "bbox": [x1, y1, x2 - x1, y2 - y1]})
    with gzip.open(out / "predictions_dev.json.gz", "wt") as fh:
        json.dump(preds, fh)
    ci = evaluate.bootstrap_ap(gt, preds, n=args.n_boot)
    n_gt = {c: 0 for c in shared}
    for a in gt["annotations"]:
        n_gt[shared[a["category_id"]]] += 1
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "split", "model", "condition", "class", "n_gt", "AP", "ci_lo", "ci_hi"])
        for c in shared:
            w.writerow([args.dataset, args.dev_file or args.dev_split, f"supervised-{Path(args.weights).stem}",
                        "supervised", c, n_gt[c], *(round(float(x), 3) for x in ci[c])])
    keep = out / "train"
    keep.mkdir(exist_ok=True)
    (keep / "weights").mkdir(exist_ok=True)
    # Both checkpoints: best.pt is picked on dev, so dev AP from it is slightly optimistic; last.pt is not picked.
    for f in ("results.csv", "args.yaml", "weights/best.pt", "weights/last.pt"):
        if (work / "train" / f).exists():
            shutil.copy(work / "train" / f, keep / f)
    shutil.rmtree(work)  # image lists are not kept (licensed data paths)
    import ultralytics
    commit = ROOT / "COMMIT"
    (out / "meta.json").write_text(json.dumps({
        **vars(args), "n_train_images": len(train), "n_dev_images": len(gt["images"]), "train_seconds": round(train_s),
        "label_map_status": map_status, "ultralytics": ultralytics.__version__,
        "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))
    print(open(out / "metrics.csv").read())


if __name__ == "__main__":
    main()
