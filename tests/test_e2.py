"""Checks for the fast bootstrap and the E2 arithmetic. Run: python tests/test_e2.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate
from e2_decompose import align, decompose

rng = np.random.default_rng(0)
N = 25
gt = {"images": [{"id": i, "file_name": f"{i}.jpg", "width": 200, "height": 200} for i in range(N)], "annotations": [],
      "categories": [{"id": 0, "name": "a"}, {"id": 1, "name": "b"}]}
preds = []
for i in range(N):
    for c in (0, 1):
        for _ in range(rng.integers(0, 4)):
            b = [float(x) for x in (*rng.uniform(0, 120, 2), *rng.uniform(20, 70, 2))]
            gt["annotations"].append({"id": len(gt["annotations"]), "image_id": i, "category_id": c, "bbox": b,
                                      "area": b[2] * b[3], "iscrowd": 0})
            preds.append({"image_id": i, "category_id": c, "score": float(rng.random()),
                          "bbox": [b[0] + float(rng.normal(0, 4)), b[1] + float(rng.normal(0, 4)), b[2], b[3]]})
        preds.append({"image_id": i, "category_id": c, "score": float(rng.random()), "bbox": [5.0, 5.0, 40.0, 40.0]})
draws = rng.integers(0, N, (60, N))
fast = evaluate.boot_matrix(gt, preds, np.array([np.bincount(d, minlength=N) for d in draws]))
m, _ = evaluate._per_image_matches(gt, preds)
for cid, name in ((0, "a"), (1, "b")):
    slow = [evaluate._ap(m[cid])] + [evaluate._ap(m[cid], d) for d in draws]
    assert 1 < slow[0] < 99 and np.allclose(fast[name], slow, atol=1e-9), name

k = lambda v: np.full(5, float(v))
d = decompose({"P0": k(10), "P2.opus": k(30), "P2.sonnet": k(20), "P3": k(50), "P1": k(40)}, k(70), truncated=["P3"])
assert (d["lexical_gain"], d["p2_gain"], d["residual_gap"]) == (20, 15, 30), d  # the truncated P3 never counts as best
assert abs(d["lexical_share"] - 0.33) < 0.01 and d["best_any"] == "P1"
small = {"images": [{"id": 0, "file_name": "7.jpg"}]}
assert all(p["image_id"] == 0 for p in align(preds, gt, small)) and len(align(preds, gt, small)) == sum(p["image_id"] == 7 for p in preds)
print("e2 self-tests pass")
from e1_prompts import top100
many = [{"image_id": i, "category_id": 0, "score": float(rng.random()), "bbox": [5.0, 5.0, 40.0, 40.0]} for i in range(N) for _ in range(150)]
cut = top100(preds + many)
assert len(cut) < len(preds + many) and evaluate.per_class_ap(gt, cut) == evaluate.per_class_ap(gt, preds + many)
print("top100 keeps AP unchanged")
