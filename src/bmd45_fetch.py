"""BMD-45 (iisc-aim/BMD-45, CC BY 4.0) for E4: fetch the frozen subset from Hugging Face and load it as COCO.

Images are fetched per file from a pinned revision, only those listed in our split files, and only on Kaggle
(user decision 2026-12-09: the ~11 GB subset never goes to the laptop). Annotation files are small and fine anywhere.

    python src/bmd45_fetch.py --split-file splits/bmd45/dev.txt     # on Kaggle: fetch + DINOv2 near-duplicate audit
Used by e1_prompts.load_shared(dataset="bmd45", split="train,val", split_file=...).
Layout under data/bmd45/ mirrors the HF repo: BMD-45-Train/_annotations.coco.json, BMD-45-Train/images_000/41.png, ...
"""
import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO, REVISION = "iisc-aim/BMD-45", "3e3f6a0b4834d282890c34986216c487914c5dff"
FOLDERS = {"train": "BMD-45-Train", "val": "BMD-45-Val"}
LOCAL_IMAGE_LIMIT = 20  # off Kaggle, refuse to fetch more images than this (tests only)


def data_dir():
    return ROOT / "data" / "bmd45"


def url(path):
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"


def _get(path):
    dest = data_dir() / path
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url(path), tmp)
            tmp.replace(dest)
            return
        except OSError:
            if attempt == 3:
                raise


def ensure(files=()):
    """Fetch both annotation files and the given image paths (repo-relative). Returns the data root."""
    for f in FOLDERS.values():
        _get(f"{f}/_annotations.coco.json")
    missing = [f for f in files if not (data_dir() / f).exists()]
    if len(missing) > LOCAL_IMAGE_LIMIT and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
        raise RuntimeError(f"{len(missing)} BMD-45 images missing; images are fetched on Kaggle only (user decision)")
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(_get, missing))
    return data_dir()


def load_bmd45(root, split):
    """Same dict shape as yolo_data.load_yolo: file_name relative to root, bbox [x, y, w, h] in pixels."""
    j = json.loads((root / FOLDERS[split] / "_annotations.coco.json").read_text())
    ids = {im["id"]: i for i, im in enumerate(j["images"])}
    return {"images": [{**im, "id": ids[im["id"]], "file_name": f"{FOLDERS[split]}/{im['file_name']}"} for im in j["images"]],
            "annotations": [{**a, "image_id": ids[a["image_id"]]} for a in j["annotations"]],
            "categories": j["categories"]}


def write_yolo_labels(root, files):
    """YOLO label .txt next to each listed image: Ultralytics looks there because BMD-45's folders are
    images_000/... rather than images/. Class index = BMD-45 category id (0-12, the same in train and val).
    Returns the class names in index order."""
    files = set(files)
    names = None
    for split in FOLDERS:
        coco = load_bmd45(root, split)
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        assert [c["id"] for c in cats] == list(range(len(cats))), "category ids must be 0..n-1"
        names = names or [c["name"] for c in cats]
        boxes = {}
        for a in coco["annotations"]:
            boxes.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            if im["file_name"] not in files:
                continue
            W, H = im["width"], im["height"]
            lines = []
            for a in boxes.get(im["id"], []):
                x, y, w, h = a["bbox"]
                lines.append(f"{a['category_id']} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            (root / im["file_name"]).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    return names


def audit(files, threshold=0.95):
    """DINOv2 CLS cosine between the parts: (test vs dev/pool) and (dev vs pool) pairs above threshold."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval().to("cuda" if torch.cuda.is_available() else "cpu")
    emb = {}
    for part, fs in files.items():
        out = []
        for i in range(0, len(fs), 32):
            ims = [Image.open(data_dir() / f).convert("RGB") for f in fs[i:i + 32]]
            with torch.no_grad():
                x = proc(images=ims, return_tensors="pt").to(model.device)
                out.append(torch.nn.functional.normalize(model(**x).last_hidden_state[:, 0], dim=1).cpu())
        emb[part] = torch.cat(out)
    report = {}
    for a, b in (("test", "dev"), ("test", "fewshot_pool"), ("dev", "fewshot_pool")):
        if a in emb and b in emb:
            sim = emb[a] @ emb[b].T
            hits = (sim > threshold).nonzero().tolist()
            report[f"{a}~{b}"] = {"pairs_over": len(hits), "max_cos": round(float(sim.max()), 4),
                                  "examples": [[files[a][i], files[b][j], round(float(sim[i, j]), 4)] for i, j in hits[:20]]}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-files", default="splits/bmd45/test.txt,splits/bmd45/dev.txt,splits/bmd45/fewshot_pool.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = {Path(p).stem: (ROOT / p).read_text().splitlines() for p in args.split_files.split(",")}
    ensure([f for fs in files.values() for f in fs])
    sizes = {p: round(sum((data_dir() / f).stat().st_size for f in fs) / 1e9, 2) for p, fs in files.items()}
    print("fetched GB per part:", sizes, flush=True)
    rep = audit(files)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    commit = ROOT / "COMMIT"
    (out / "audit.json").write_text(json.dumps({"revision": REVISION, "gb_per_part": sizes, "near_duplicates": rep,
                                                "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))
    print(json.dumps(rep, indent=1)[:3000])


if __name__ == "__main__":
    main()
