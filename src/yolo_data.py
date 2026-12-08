"""(Named yolo_data, not datasets, so it never shadows the Hugging Face datasets package.)
Load YOLO-format detection datasets as COCO-format dicts in memory.

    root = find_root("rsud20k")            # on Kaggle, with the dataset attached
    coco = load_yolo(root, "val")
    # {"images": [...], "annotations": [...], "categories": [...]}, boxes in COCO xywh pixels

Supported layouts (detected automatically):
    RSUD20K       root/images/<split>/*.jpg  root/labels/<split>/*.txt  root/classes.txt
    BNVD          root/images/*.jpg          root/labels/*.txt          root/Classes.txt   (split="")
    Poribohon-BD  root/<split>/images/*.jpg  root/<split>/labels/*.txt  root/data.yaml
Conversion is cheap, so kernels convert on the fly instead of storing converted copies of
licensed data. Image ids are stable: sorted file names within a split, numbered from 0.
"""
import glob
from pathlib import Path

from PIL import Image

MARKERS = ("classes.txt", "Classes.txt", "data.yaml")


def find_root(name, base="/kaggle/input"):
    """Find an attached Kaggle dataset by the folder that holds its class list."""
    for m in MARKERS:
        hits = sorted(Path(p).parent for p in glob.glob(f"{base}/**/{m}", recursive=True) if name.lower() in p.lower())
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no class list for {name} under {base}")


def class_names(root):
    for m in MARKERS[:2]:
        if (root / m).exists():
            return [l.strip() for l in (root / m).read_text().splitlines() if l.strip()]
    import yaml
    return list(yaml.safe_load((root / "data.yaml").read_text())["names"])


def split_dirs(root, split):
    """(image_dir, label_dir) for a split; split="" means a flat dataset with no splits."""
    if split and (root / split / "images").is_dir():
        return root / split / "images", root / split / "labels"
    return root / "images" / split, root / "labels" / split


def load_yolo(root, split):
    root = Path(root)
    names = class_names(root)
    img_dir, lab_dir = split_dirs(root, split)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for img_id, p in enumerate(files):
        w, h = Image.open(p).size  # reads the header only
        coco["images"].append({"id": img_id, "file_name": p.relative_to(root).as_posix(), "width": w, "height": h})
        lab = lab_dir / (p.stem + ".txt")
        if not lab.exists():
            continue
        for line in lab.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue  # counted as malformed by audit.py
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            # Clip to the image: 1.3% of BNVD boxes extend past the border (audit, 2026-12-09).
            x1, y1 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
            x2, y2 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
            if x2 <= x1 or y2 <= y1:
                continue
            coco["annotations"].append({
                "id": len(coco["annotations"]), "image_id": img_id, "category_id": c, "iscrowd": 0,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
    return coco
