"""E0 sanity check: run each detector on N fixed COCO val2017 images and compute COCO AP.

All 80 COCO class names are given as the vocabulary (full-vocabulary mode). If a model's AP
is far below its published zero-shot COCO number, its wrapper in src/models.py is broken.
N=50 is a small sample, so expect a few AP points of noise either way.

Run (Kaggle GPU, via kaggle/push.py):  python src/e0_coco.py --out results/e0_coco
Run (local smoke test, CPU):           python src/e0_coco.py --n 2 --models owlv2 --out results/smoke
Out: <out>/predictions_<model>.json (COCO results format), metrics.csv, meta.json
"""
import argparse
import csv
import io
import json
import platform
import random
import time
import urllib.request
import zipfile
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"


def coco_val(data_dir):
    ann = data_dir / "instances_val2017.json"
    if not ann.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ANN_URL).read()))
        ann.write_bytes(z.read("annotations/instances_val2017.json"))
    return ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gdino-tiny,gdino-base,owlv2,yolo-world,yoloe")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/coco")
    ap.add_argument("--fp16", action="store_true", help="fp16 autocast for GDINO/OWLv2 (validate on E0 first)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import models
    models.set_fp16(args.fp16)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt = COCO(str(coco_val(Path(args.data))))
    cat_ids = sorted(gt.getCatIds())
    names = [gt.cats[c]["name"] for c in cat_ids]
    # Fixed sample of images that have at least one annotation.
    ids = sorted(i for i in gt.getImgIds() if gt.getAnnIds(imgIds=i, iscrowd=False))
    ids = sorted(random.Random(args.seed).sample(ids, args.n))
    images = {i: Image.open(io.BytesIO(urllib.request.urlopen(IMG_URL.format(i)).read())).convert("RGB") for i in ids}

    rows, timing = [], {}
    for name in args.models.split(","):
        t0 = time.time()
        try:
            det = models.load(name)
            preds = []
            for i, img in images.items():
                boxes, scores, labels = det.predict(img, names)
                for (x1, y1, x2, y2), s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
                    preds.append({"image_id": i, "category_id": cat_ids[l], "score": round(s, 5),
                                  "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]})
            (out / f"predictions_{name}.json").write_text(json.dumps(preds))
            ev = COCOeval(gt, gt.loadRes(preds), "bbox")
            ev.params.imgIds = ids
            ev.evaluate(); ev.accumulate(); ev.summarize()
            rows.append({"model": name, "AP": round(ev.stats[0] * 100, 2), "AP50": round(ev.stats[1] * 100, 2),
                         "n_images": len(ids), "n_preds": len(preds), "status": "ok"})
        except Exception as e:  # keep going so one broken wrapper doesn't waste the GPU session
            rows.append({"model": name, "AP": "", "AP50": "", "n_images": len(ids), "n_preds": "",
                         "status": f"error: {type(e).__name__}: {e}"[:300]})
        timing[name] = round(time.time() - t0, 1)
        print(rows[-1], flush=True)

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    import importlib.metadata as md
    import torch
    meta = {"script": "src/e0_coco.py", "args": vars(args), "image_ids": ids, "seconds_per_model": timing,
            "checkpoints": models.CHECKPOINTS, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "packages": {p: md.version(p) for p in ["torch", "torchvision", "transformers", "ultralytics", "pycocotools"]
                         if _installed(p)},
            "commit": _commit()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def _installed(p):
    import importlib.metadata as md
    try:
        md.version(p); return True
    except md.PackageNotFoundError:
        return False


def _commit():
    # On Kaggle there is no git; kaggle/push.py writes the commit hash into COMMIT.
    p = Path(__file__).resolve().parent.parent / "COMMIT"
    if p.exists():
        return p.read_text().strip()
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    main()
