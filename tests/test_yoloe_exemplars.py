"""YOLOE exemplar prompts: k=1 must equal Ultralytics' own reference-image call, and text prompts must work afterwards.
Run: PYTHONPATH=src python tests/test_yoloe_exemplars.py   (needs the local crops in results/crops-poribohon_*)
"""
from pathlib import Path

import numpy as np
from PIL import Image

import models

crops = sorted(Path("results").glob("crops-poribohon_*/crops/cng/*.jpg"))
images = [Image.open(p).convert("RGB") for p in crops[:3]]
boxes = [(0.1 * i.width, 0.1 * i.height, 0.9 * i.width, 0.9 * i.height) for i in images]
target = images[2]
det = models.load("yoloe")
before = det.predict(target, ["car"])
e = det.embed_exemplars(list(zip(images[:2], boxes[:2])))
assert e.shape[:2] == (1, 2), e.shape
det.set_exemplars([e[:, :1]])
ours = det.detect(target)
after = det.predict(target, ["car"])
assert np.allclose(before[1], after[1], atol=1e-4), "text prompts changed after an exemplar prompt"
r = det.model.predict(target, refer_image=images[0], visual_prompts={"bboxes": np.array([boxes[0]]), "cls": np.array([0])},
                      conf=0.001, max_det=models.MAX_DET, verbose=False, device=models.DEVICE)[0]
theirs = r.boxes.conf.cpu().numpy()
assert len(ours[1]) == len(theirs) and np.allclose(ours[1], theirs, atol=1e-3), (ours[1][:5], theirs[:5])
det.set_exemplars([e, e[:, 1:]])
assert set(det.detect(target)[2]) <= {0, 1}
print(f"ok: {len(theirs)} boxes, top score {theirs.max():.3f}")
