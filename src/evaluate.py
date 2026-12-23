"""Per-class AP with image-level bootstrap CIs, and paired bootstrap comparisons between conditions.

    gt    = COCO-format dict (images, annotations, categories)
    preds = list of {"image_id", "category_id", "bbox": [x,y,w,h], "score"}
    ap    = per_class_ap(gt, preds)                       # {class_name: AP (COCO AP@[.5:.95], 0-100)}
    ci    = bootstrap_ap(gt, preds, n=1000, seed=0)       # {class_name: (AP, lo, hi)}
    diff  = paired_bootstrap(gt, preds_a, preds_b, ...)   # {class_name: (AP_a - AP_b, lo, hi, p)}

Bootstrap resamples IMAGES with replacement (CLAUDE.md: 1,000 resamples, 95% CI). For the
paired test both conditions are scored on the same resampled images, so image difficulty cancels.
COCOeval is slow to rerun, so the bootstrap reuses COCOeval's per-image matching (evalImgs) and
recomputes AP from resampled per-image matches: identical to rerunning COCOeval on duplicated images.
"""
import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IOUS = np.linspace(0.5, 0.95, 10)
RECALL = np.linspace(0, 1, 101)


def _coco(gt):
    c = COCO()
    c.dataset = gt
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def _per_image_matches(gt, preds):
    """For each class: list over images of (scores, tp[iou, det], n_gt). Uses COCOeval's matching."""
    # pycocotools marks a match by storing the matched GT id and treats id 0 as "unmatched", so a GT
    # with id 0 can never be matched. Our loaders number from 0: renumber from 1 (bug found 2026-12-09).
    gt = {**gt, "annotations": [{**a, "id": i + 1} for i, a in enumerate(gt["annotations"])]}
    g = _coco(gt)
    with contextlib.redirect_stdout(io.StringIO()):
        d = g.loadRes(preds) if preds else None
    if d is None:
        d = _coco({**gt, "annotations": []})
    ev = COCOeval(g, d, "bbox")
    ev.params.areaRng, ev.params.areaRngLbl = [[0, 1e10]], ["all"]
    ev.params.maxDets = [100]
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
    img_ids = ev.params.imgIds
    out = {}
    for ci, cid in enumerate(ev.params.catIds):
        rows = []
        for ii in range(len(img_ids)):
            e = ev.evalImgs[ci * len(img_ids) + ii]
            if e is None:
                rows.append((np.zeros(0), np.zeros((len(IOUS), 0), bool), 0))
                continue
            keep = ~np.asarray(e["gtIgnore"], bool)
            dm, di = np.asarray(e["dtMatches"]), np.asarray(e["dtIgnore"], bool)
            valid = ~di.any(0) if di.size else np.zeros(0, bool)
            rows.append((np.asarray(e["dtScores"])[valid], dm[:, valid] > 0, int(keep.sum())))
        out[cid] = rows
    return out, img_ids


def _ap(rows, idx=None):
    """COCO-style 101-point AP averaged over IoU thresholds, from per-image rows (optionally resampled)."""
    rows = rows if idx is None else [rows[i] for i in idx]
    n_gt = sum(r[2] for r in rows)
    if n_gt == 0:
        return np.nan
    scores = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0)
    if scores.size == 0:
        return 0.0
    tp = np.concatenate([r[1] for r in rows], axis=1)
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[:, order]
    aps = []
    for t in range(len(IOUS)):
        ctp = np.cumsum(tp[t])
        cfp = np.cumsum(~tp[t])
        rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
        prec = np.maximum.accumulate(prec[::-1])[::-1]  # make precision monotone
        q = np.searchsorted(rec, RECALL, side="left")
        aps.append(np.mean([prec[i] if i < len(prec) else 0.0 for i in q]))
    return 100 * float(np.mean(aps))


def boot_matrix(gt, preds, counts):
    """{class: array of AP, first the full sample, then one per row of counts (resamples x images: how often
    each image was drawn)}. Same AP as _ap, but sorts once: only true-positive ranks can change the curve."""
    names = {c["id"]: c["name"] for c in gt["categories"]}
    m, ids = _per_image_matches(gt, preds)
    counts = np.vstack([np.ones(len(ids), int), counts])
    out = {}
    for c, rows in m.items():
        n_gt = counts @ np.array([r[2] for r in rows])
        scores = np.concatenate([r[0] for r in rows])
        order = np.argsort(-scores, kind="mergesort")
        img = np.repeat(np.arange(len(rows)), [len(r[0]) for r in rows])[order]
        tp = np.concatenate([r[1] for r in rows], axis=1)[:, order]
        ap = np.full(len(counts), np.nan)
        for b, w in enumerate(counts):
            if n_gt[b] == 0:
                continue
            w = w[img]
            seen, total = np.cumsum(w), 0.0
            for t in range(len(IOUS)):
                hit = tp[t]
                ctp = np.cumsum(w[hit])
                prec = np.maximum.accumulate((ctp / np.maximum(seen[hit], 1))[::-1])[::-1]
                q = np.searchsorted(ctp / n_gt[b], RECALL, side="left")
                total += np.append(prec, 0.0)[q].mean() if len(prec) else 0.0
            ap[b] = 100 * total / len(IOUS)
        out[names[c]] = ap
    return out


def per_class_ap(gt, preds):
    names = {c["id"]: c["name"] for c in gt["categories"]}
    m, _ = _per_image_matches(gt, preds)
    return {names[c]: _ap(rows) for c, rows in m.items()}


def bootstrap_ap(gt, preds, n=1000, seed=0):
    names = {c["id"]: c["name"] for c in gt["categories"]}
    m, ids = _per_image_matches(gt, preds)
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, len(ids), len(ids)) for _ in range(n)]
    out = {}
    for c, rows in m.items():
        bs = np.array([_ap(rows, s) for s in samples])
        out[names[c]] = (_ap(rows), *np.nanpercentile(bs, [2.5, 97.5]))
    return out


def paired_bootstrap(gt, preds_a, preds_b, n=1000, seed=0):
    """AP_a - AP_b per class with 95% CI and a two-sided bootstrap p-value (share of resamples crossing 0)."""
    names = {c["id"]: c["name"] for c in gt["categories"]}
    ma, ids = _per_image_matches(gt, preds_a)
    mb, _ = _per_image_matches(gt, preds_b)
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, len(ids), len(ids)) for _ in range(n)]
    out = {}
    for c in ma:
        d = np.array([_ap(ma[c], s) - _ap(mb[c], s) for s in samples])
        d = d[~np.isnan(d)]
        obs = _ap(ma[c]) - _ap(mb[c])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if d.size else np.nan
        out[names[c]] = (obs, *np.percentile(d, [2.5, 97.5]), p)
    return out
