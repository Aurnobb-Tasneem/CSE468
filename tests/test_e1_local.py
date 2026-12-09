"""Local end-to-end check of the E1 runner and two model-wrapper properties (needs the models; GPU helps).
  1. OWLv2 one-pass per_class scores equal prompting each class alone.
  2. Grounding DINO token-budgeted chunks never exceed 250 tokens.
  3. e1_prompts.py runs single + full mode on a tiny fake dataset and writes sane metrics.
Run: .venv-ml/Scripts/python -X utf8 tests/test_e1_local.py <any_jpg_with_cars>"""
import csv, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import models

img = Image.open(sys.argv[1]).convert("RGB")
owl = models.load("owlv2")
texts = ["car", "small green three-wheeled vehicle", "person"]
b, s, l = owl.predict(img, texts, per_class=True)
for j, t in enumerate(texts):
    b1, s1, _ = owl.predict(img, [t])
    assert np.allclose(np.sort(s[l == j])[::-1][:50], np.sort(s1)[::-1][:50], atol=1e-5), t
print("1. OWLv2 per_class == single-prompt: ok")

gd = models.load("gdino-tiny")
long = [f"long description number {i} of a vehicle with a metal cage cabin" for i in range(30)]
st = gd.chunks(long)
for i, j in zip(st, st[1:] + [len(long)]):
    n = len(gd.proc.tokenizer(" ".join(c + "." for c in long[i:j]))["input_ids"])
    assert n <= 250, n
assert len(st) > 1
print(f"2. GDINO chunks {st}: ok")
import time
pr = ["car", "small green three-wheeled vehicle with a metal cage", "person", "bus"]
t = time.time(); bb, ss, ll = gd.predict_single(img, pr); tb = time.time() - t
t = time.time()
for j, p in enumerate(pr):
    b1, s1, _ = gd.predict(img, [p])
    top = np.sort(ss[ll == j])[::-1][:50]
    assert np.allclose(top, np.sort(s1)[::-1][:50], atol=2e-3), (p, top[:3], np.sort(s1)[::-1][:3])
print(f"2b. GDINO batched single == one pass per class: ok (batched {tb:.1f}s vs loop {time.time() - t:.1f}s)")

# Label = OWLv2's own top "car" box, so a correct runner must score car P0 AP high (catches box-format bugs).
bc, sc, _ = owl.predict(img, ["car"])
x1, y1, x2, y2 = bc[0]; W, H = img.size
car_label = f"6 {(x1 + x2) / 2 / W} {(y1 + y2) / 2 / H} {(x2 - x1) / W} {(y2 - y1) / H}\n"

with tempfile.TemporaryDirectory() as d:
    root = Path(d) / "rsud20k-fake"
    (root / "images/val").mkdir(parents=True); (root / "labels/val").mkdir(parents=True)
    names = ["person", "rickshaw", "rickshaw van", "auto rickshaw", "truck", "pickup truck", "private car",
             "motorcycle", "bicycle", "bus", "micro bus", "covered van", "human hauler"]
    (root / "classes.txt").write_text("\n".join(names))
    for k in range(3):
        img.save(root / f"images/val/{k}.jpg")
        (root / f"labels/val/{k}.txt").write_text(car_label)
    out = Path(d) / "out"
    for model, mode in [("owlv2", "single"), ("owlv2", "full"), ("yolo-world", "single")]:
        r = subprocess.run([sys.executable, "-X", "utf8", str(REPO / "src/e1_prompts.py"), "--dataset", "rsud20k",
                            "--split", "val", "--model", model, "--prompts", "prompts/v1_draft.json",
                            "--conditions", "P0,P6,C1", "--mode", mode, "--n-boot", "20",
                            "--data-base", d, "--out", str(out / f"{model}_{mode}")],
                           cwd=REPO, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        rows = list(csv.DictReader(open(out / f"{model}_{mode}/metrics.csv", encoding="utf-8")))
        conds = {x["condition"] for x in rows}
        assert {"P0", "P6.0", "C1"} <= conds, conds
        assert {x["class"] for x in rows if x["condition"] == "C1"} == {"car", "motorcycle", "bicycle", "person"}
        car = [x for x in rows if x["class"] == "car" and x["condition"] == "P0"][0]
        assert car["n_gt"] == "3", car
        if model == "owlv2":
            assert float(car["AP"]) > 50, car
        print(f"3. {model} {mode}: {len(rows)} rows, car P0 AP={car['AP']} (fake data; not a result)")
print("all e1 local checks pass")
