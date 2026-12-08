"""(Named yolo_data, not datasets, so it never shadows the Hugging Face datasets package.)
Load YOLO-format detection datasets (RSUD20K, BNVD, ...) as COCO-format dicts in memory.

    coco = load_yolo("/path/rsud20k", "val", classes_file="classes.txt")
    # {"images": [...], "annotations": [...], "categories": [...]}, boxes in COCO xywh pixels

Conversion is cheap, so kernels convert on the fly instead of storing converted copies of
licensed data. Image ids are stable: sorted file names within a split, numbered from 0.
"""
import glob
from pathlib import Path

from PIL import Image


def find_root(name, marker="classes.txt", base="/kaggle/input"):
    """Find an attached Kaggle dataset by the folder that holds its class list."""
    hits = [Path(p).parent for p in glob.glob(f"{base}/**/{marker}", recursive=True) if name in p]
    if not hits:
        raise FileNotFoundError(f"no {marker} for {name} under {base}")
    return hits[0]


def load_yolo(root, split, classes_file="classes.txt"):
    root = Path(root)
    names = [l.strip() for l in (root / classes_file).read_text().splitlines() if l.strip()]
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    files = sorted(p for p in (root / "images" / split).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for img_id, p in enumerate(files):
        w, h = Image.open(p).size  # reads the header only
        coco["images"].append({"id": img_id, "file_name": f"images/{split}/{p.name}", "width": w, "height": h})
        lab = root / "labels" / split / (p.stem + ".txt")
        if not lab.exists():
            continue
        for line in lab.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue  # counted as malformed by audit.py
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            coco["annotations"].append({
                "id": len(coco["annotations"]), "image_id": img_id, "category_id": c, "iscrowd": 0,
                "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h], "area": bw * w * bh * h})
    return coco
