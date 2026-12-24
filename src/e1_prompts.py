"""E1: zero-shot detection under each prompt condition, scored per class with bootstrap CIs.

Run (Kaggle, dataset attached):
  python src/e1_prompts.py --dataset rsud20k --split val --model owlv2 \
      --prompts prompts/v1.json --conditions P0,P1,P5 --mode single --out results/{run_id}
  # datasets with our own splits: --split "" (BNVD) or --split train,valid,test (Poribohon)
  #   plus --split-file splits/bnvd/dev.txt to keep only those images
  # --max-images N for a smoke test (numbers from it are not results)

Prompt resolution (prompts/*.json, "classes" -> shared class -> condition):
  a string is one prompt; a list (P6) becomes P6.0, P6.1, ...; a dict (P2/P4 per writer) becomes P2.<writer>.
  single mode: each class is prompted alone, and classes with no prompt for a condition are skipped.
  full mode:   all classes in one vocabulary; a class missing the condition falls back to its P0
               and is not scored (so C1 renames only the familiar classes, the rest stay as P0).
Dataset labels map to shared classes via configs/label_map.json; a trailing "?" (undecided) is ignored
here so smoke tests can run, but meta.json records the map status.
Out: predictions_<cond>.json.gz, metrics.csv (one row per condition x class), meta.json
"""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def expand(entry, cond):
    """{sub-condition name: prompt} for one class and one base condition."""
    v = entry.get(cond)
    if v is None or v == "" or v == [] or v == {}:
        return {}
    if isinstance(v, list):
        return {f"{cond}.{i}": s for i, s in enumerate(v)}
    if isinstance(v, dict):
        return {f"{cond}.{k}": s for k, s in v.items()}
    return {cond: v}


def prompt_table(prompts, classes, conditions):
    """{sub-condition: {class: prompt}} for the classes that have that sub-condition."""
    table = {}
    for cond in conditions:
        for cls in classes:
            for sub, s in expand(prompts["classes"].get(cls, {}), cond).items():
                table.setdefault(sub, {})[cls] = s
    return table


def dedupe(table):
    """Single-class mode: a (class, prompt text) pair already run under an earlier sub-condition is not run
    again (e.g. P1 "car" = P0 "car"). Returns (alias {(sub, class): earlier sub}, table without the repeats)."""
    seen, alias, out = {}, {}, {}
    for sub, cls_prompt in table.items():
        out[sub] = {}
        for c, text in cls_prompt.items():
            key = (c, text.strip().lower())
            if key in seen:
                alias[(sub, c)] = seen[key]
            else:
                seen[key] = sub
                out[sub][c] = text
    return alias, out


def load_shared(dataset, split, split_file="", data_base="/kaggle/input", max_images=0):
    """GT for the requested official split(s) (and optional frozen split file) as one COCO dict whose
    categories are the shared class names from configs/label_map.json. Returns (root, gt, shared, map_status)."""
    from yolo_data import find_root, load_yolo
    lmap_all = json.loads((ROOT / "configs/label_map.json").read_text(encoding="utf-8"))
    lmap = {k: v.rstrip("?") for k, v in lmap_all[dataset].items()}
    keep = set((ROOT / split_file).read_text().splitlines()) if split_file else None
    if dataset == "bmd45":  # fetched from Hugging Face, not a Kaggle dataset (bmd45_fetch.py)
        from bmd45_fetch import ensure, load_bmd45 as load_yolo
        assert keep, "bmd45 needs a split file (only the frozen subset is fetched)"
        root = ensure(sorted(keep))
    else:
        root = find_root(dataset, data_base)
    shared = sorted(set(lmap.values()))
    cid = {c: i for i, c in enumerate(shared)}
    gt = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for c, i in cid.items()]}
    for sp in split.split(",") if split else [""]:
        coco = load_yolo(root, sp)
        names = {c["id"]: c["name"] for c in coco["categories"]}
        new_id = {}
        for im in coco["images"]:
            if keep is None or im["file_name"] in keep:
                new_id[im["id"]] = len(gt["images"])
                gt["images"].append({**im, "id": new_id[im["id"]]})
        for a in coco["annotations"]:
            if a["image_id"] in new_id and names[a["category_id"]] in lmap:
                gt["annotations"].append({**a, "id": len(gt["annotations"]), "image_id": new_id[a["image_id"]],
                                          "category_id": cid[lmap[names[a["category_id"]]]]})
    if max_images:
        gt["images"] = gt["images"][:max_images]
        ids = {im["id"] for im in gt["images"]}
        gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]
    assert gt["images"], "no images selected"
    return root, gt, shared, lmap_all["status"]


def top100(preds):
    """The 100 best detections per image and class: all that COCO scoring reads (maxDets=100)."""
    n, out = {}, []
    for p in sorted(preds, key=lambda p: -p["score"]):
        k = (p["image_id"], p["category_id"])
        n[k] = n.get(k, 0) + 1
        if n[k] <= 100:
            out.append(p)
    return out


def save_condition(out, args, model, mode, sub, gt, shared, preds, cls_prompt):
    """Write one condition's predictions (and the ground truth, once) and return its metrics rows.
    With --n-boot 0 the CIs stay empty: bootstrap later on a CPU from the saved files."""
    import evaluate
    preds = top100(preds)
    with gzip.open(out / f"predictions_{sub}.json.gz", "wt") as fh:
        json.dump(preds, fh)
    if not (out / "gt.json.gz").exists():
        with gzip.open(out / "gt.json.gz", "wt") as fh:
            json.dump(gt, fh)
    if args.n_boot:
        ci = evaluate.bootstrap_ap(gt, preds, n=args.n_boot)
    else:
        ci = {c: (v, None, None) for c, v in evaluate.per_class_ap(gt, preds).items()}
    n_gt = {c: 0 for c in shared}
    for a in gt["annotations"]:
        n_gt[shared[a["category_id"]]] += 1
    r3 = lambda v: "" if v is None else round(v, 3)
    return [{"dataset": args.dataset, "split": args.split_file or args.split, "model": model, "mode": mode,
             "condition": sub, "class": c, "prompt": cls_prompt[c], "n_gt": n_gt[c], "AP": r3(ci[c][0]),
             "ci_lo": r3(ci[c][1]), "ci_hi": r3(ci[c][2]), "same_as": ""}
            for c in cls_prompt]  # only classes that really had this condition are scored


def write_metrics(out, rows):
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True, help='official split(s), comma-separated; "" for flat')
    ap.add_argument("--split-file", default="", help="keep only images listed here (our frozen splits)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--mode", choices=["single", "full"], required=True)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--data-base", default="/kaggle/input", help="where datasets are mounted")
    ap.add_argument("--fp16", action="store_true", help="fp16 autocast for GDINO/OWLv2 (validate on E0 first)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import models
    models.set_fp16(args.fp16)

    root, gt, shared, map_status = load_shared(args.dataset, args.split, args.split_file, args.data_base,
                                               args.max_images)
    cid = {c: i for i, c in enumerate(shared)}

    prompts = json.loads((ROOT / args.prompts).read_text(encoding="utf-8"))
    table = prompt_table(prompts, shared, args.conditions.split(","))
    alias = {}  # (sub, class) -> earlier sub with the identical prompt text for that class (single mode only)
    if args.mode == "single":
        alias, table = dedupe(table)
    p0 = prompt_table(prompts, shared, ["P0"]).get("P0", {})
    det = models.load(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for sub, cls_prompt in table.items():
        if not cls_prompt:
            continue
        preds = []
        if args.mode == "full":
            vocab = [c for c in shared if c in cls_prompt or c in p0]
            texts = [cls_prompt.get(c, p0.get(c)) for c in vocab]
            for im in gt["images"]:
                b, s, l = det.predict(Image.open(root / im["file_name"]).convert("RGB"), texts)
                preds += [{"image_id": im["id"], "category_id": cid[vocab[k]], "score": float(sc),
                           "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]}
                          for (x1, y1, x2, y2), sc, k in zip(b, s, l)]
        elif hasattr(det, "predict_single"):  # one call per image scores every class alone (OWLv2, GDINO batch)
            vocab = list(cls_prompt)
            for im in gt["images"]:
                b, s, l = det.predict_single(Image.open(root / im["file_name"]).convert("RGB"),
                                             [cls_prompt[c] for c in vocab])
                preds += [{"image_id": im["id"], "category_id": cid[vocab[k]], "score": float(sc),
                           "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]}
                          for (x1, y1, x2, y2), sc, k in zip(b, s, l)]
        else:  # class-outer loop, so Ultralytics re-encodes the text only once per class
            for c, text in cls_prompt.items():
                for im in gt["images"]:
                    b, s, _ = det.predict(Image.open(root / im["file_name"]).convert("RGB"), [text])
                    preds += [{"image_id": im["id"], "category_id": cid[c], "score": float(sc),
                               "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]}
                              for (x1, y1, x2, y2), sc in zip(b, s)]
        rows += save_condition(out, args, args.model, args.mode, sub, gt, shared, preds, cls_prompt)
        print(f"{sub}: done at {time.time() - t0:.0f}s", flush=True)
    by_key = {(r["condition"], r["class"]): r for r in rows}
    for (sub, c), src in alias.items():  # identical prompt => identical single-class result: copy, marked
        rows.append({**by_key[(src, c)], "condition": sub, "same_as": src})
    write_metrics(out, rows)
    import transformers
    import ultralytics
    commit = ROOT / "COMMIT"
    (out / "meta.json").write_text(json.dumps({
        **vars(args), "n_images": len(gt["images"]), "checkpoint": models.CHECKPOINTS[args.model],
        "label_map_status": map_status, "prompts_version": prompts.get("version"),
        "transformers": transformers.__version__, "ultralytics": ultralytics.__version__,
        "seconds": round(time.time() - t0), "commit": commit.read_text().strip() if commit.exists() else ""}, indent=1))


if __name__ == "__main__":
    main()
