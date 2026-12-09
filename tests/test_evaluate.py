"""Self-test for src/evaluate.py: our AP must equal pycocotools' AP; bootstrap and paired tests behave.
Run: .venv-ml/Scripts/python tests/test_evaluate.py"""
import contextlib, io, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import evaluate as E
from pycocotools.cocoeval import COCOeval

rng = random.Random(0)
gt = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "cng"}, {"id": 1, "name": "bus"}]}
good, bad = [], []
for i in range(60):
    gt["images"].append({"id": i, "width": 640, "height": 480})
    for _ in range(rng.randint(0, 3)):
        c = rng.randint(0, 1); x, y = rng.uniform(0, 500), rng.uniform(0, 350); w, h = rng.uniform(30, 120), rng.uniform(30, 120)
        gt["annotations"].append({"id": len(gt["annotations"]) + 1, "image_id": i, "category_id": c,
                                  "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        j = lambda: rng.uniform(-8, 8)
        good.append({"image_id": i, "category_id": c, "bbox": [x + j(), y + j(), w + j(), h + j()], "score": rng.uniform(.3, 1)})
        bad.append({"image_id": i, "category_id": c, "bbox": [x + 3 * j(), y + 3 * j(), w, h], "score": rng.uniform(0, 1)})
    good.append({"image_id": i, "category_id": rng.randint(0, 1), "bbox": [10, 10, 50, 50], "score": rng.uniform(0, .5)})

ours = E.per_class_ap(gt, good)
g = E._coco(gt)
for cid, name in [(0, "cng"), (1, "bus")]:
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(g, g.loadRes(good), "bbox"); ev.params.catIds = [cid]; ev.evaluate(); ev.accumulate(); ev.summarize()
    assert abs(ours[name] - ev.stats[0] * 100) < 0.05, (name, ours[name], ev.stats[0] * 100)
ci = E.bootstrap_ap(gt, good, n=200)
assert all(t[1] <= t[0] <= t[2] for t in ci.values())
pd = E.paired_bootstrap(gt, good, bad, n=200)
assert all(t[0] > 0 and t[3] < 0.05 for t in pd.values())
assert all(abs(t[0]) < 1e-9 for t in E.paired_bootstrap(gt, good, good, n=50).values())
# Regression (2026-12-09): one perfect detection of a GT whose id is 0 must give AP 100, not 0.
one = {"images": [{"id": 0, "width": 100, "height": 100}], "categories": [{"id": 0, "name": "car"}],
       "annotations": [{"id": 0, "image_id": 0, "category_id": 0, "iscrowd": 0, "bbox": [10, 10, 50, 50], "area": 2500}]}
assert E.per_class_ap(one, [{"image_id": 0, "category_id": 0, "score": 0.9, "bbox": [10, 10, 50, 50]}])["car"] == 100.0
print("evaluate self-tests pass")
