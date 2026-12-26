"""Course demo: is it the word or the object?

Upload a traffic image and compare four ways of asking a detector for the same vehicle:
  P0  its local name                (e.g. "CNG")
  P1  a common English name         (e.g. "auto rickshaw")
  P2  a name-free visual description (e.g. "small green three-wheeled vehicle with a metal cage cabin")
  P7  an image exemplar: a crop of one such vehicle (OWLv2 image-guided detection)
If any of the others finds the vehicle and P0 does not, the detector failed on the WORD, not the object.
Picking a vehicle fills in the frozen prompts used in the experiments (prompts/v1.json); you can edit them.

Run:  .venv-ml/Scripts/python demo/app.py      (CPU works, just slower; a GPU is used if present)
Then open the local URL it prints. Pass --share for a public link (e.g. on Colab).
"""
import json
import sys
from pathlib import Path

import gradio as gr
import torch
import torchvision
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import models  # noqa: E402

TEXT_MODELS = ["owlv2", "gdino-tiny", "gdino-base", "yolo-world", "yoloe"]
PROMPTS = json.loads((ROOT / "prompts/v1.json").read_text(encoding="utf-8"))["classes"]
_cache = {}


def get(name):
    if name not in _cache:
        _cache[name] = models.load(name)
    return _cache[name]


def draw(image, boxes, scores, thr, color, top=None):
    keep = scores >= thr
    boxes, scores = torch.as_tensor(boxes[keep]).float(), torch.as_tensor(scores[keep]).float()
    if len(boxes):
        k = torchvision.ops.nms(boxes, scores, 0.5)  # wrappers return raw overlapping candidates
        boxes, scores = boxes[k][:top], scores[k][:top]  # nms sorts best first
    out = image.copy()
    d = ImageDraw.Draw(out)
    for (x1, y1, x2, y2), s in zip(boxes.tolist(), scores.tolist()):
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        d.text((x1 + 3, y1 + 2), f"{s:.2f}", fill=color)
    return out, len(boxes)


def fill(vehicle):
    e = PROMPTS[vehicle]
    return e["P0"], e["P1"], e["P2"]["opus"]


def run(image, model, name, english, description, exemplar, thr_text, top_ex):
    if image is None:
        raise gr.Error("Upload a traffic image first.")
    image = image.convert("RGB")
    outs, notes = [], []
    for label, text, color in [("P0 local name", name, "red"), ("P1 English name", english, "orange"),
                               ("P2 description", description, "blue")]:
        if text and text.strip():
            b, s, _ = get(model).predict(image, [text.strip()])
            img, n = draw(image, b, s, thr_text, color)
            notes.append(f"{label}: {n} box(es)")
        else:
            img = None
            notes.append(f"{label}: (no prompt given)")
        outs.append(img)
    if exemplar is not None:
        b, s, _ = get("owlv2").predict_exemplars(image, [exemplar.convert("RGB")])
        img, n = draw(image, b, s, 0, "green", int(top_ex))
        notes.append(f"P7 exemplar (OWLv2): best {n} match(es)")
    else:
        img = None
        notes.append("P7 exemplar: (no crop given)")
    outs.append(img)
    return (*outs, " | ".join(notes))


with gr.Blocks(title="Word or object?") as app:
    gr.Markdown("## Is it the word or the object?\nCompare a detector prompted with a vehicle's **local name**, "
                "a **common English name**, a **name-free description**, and an **image exemplar**.")
    with gr.Row():
        image = gr.Image(type="pil", label="Traffic image")
        exemplar = gr.Image(type="pil", label="P7: exemplar crop (optional). Crop TIGHTLY around one vehicle: other objects in the crop can hijack the query")
    with gr.Row():
        model = gr.Dropdown(TEXT_MODELS, value="owlv2", label="Detector for P0 / P1 / P2")
        vehicle = gr.Dropdown(list(PROMPTS), value="CNG", label="Vehicle (fills in the prompts)")
        name = gr.Textbox(fill("CNG")[0], label="P0: local name")
        english = gr.Textbox(fill("CNG")[1], label="P1: common English name")
        description = gr.Textbox(fill("CNG")[2], label="P2: visual description, no name (max ~14 words)")
    with gr.Row():
        thr_text = gr.Slider(0.05, 0.9, value=0.25, step=0.01, label="Score threshold (P0 / P1 / P2)")
        # A count, not a threshold: each exemplar's scores sit in a different range.
        top_ex = gr.Slider(1, 20, value=3, step=1, label="P7: show the best N matches (always shows N, even if the vehicle is absent)")
    go = gr.Button("Detect", variant="primary")
    with gr.Row():
        o0, o1 = gr.Image(label="P0: local name"), gr.Image(label="P1: common English name")
    with gr.Row():
        o2, o7 = gr.Image(label="P2: description"), gr.Image(label="P7: exemplar")
    summary = gr.Textbox(label="Summary")
    vehicle.change(fill, vehicle, [name, english, description])
    go.click(run, [image, model, name, english, description, exemplar, thr_text, top_ex], [o0, o1, o2, o7, summary])

if __name__ == "__main__":
    app.launch(share="--share" in sys.argv)
