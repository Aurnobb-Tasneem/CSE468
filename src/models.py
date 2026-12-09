"""Zero-shot detector wrappers with one shared interface.

    det = load("gdino-tiny")
    boxes, scores, labels = det.predict(pil_image, ["car", "bus"])
    # boxes: (N, 4) xyxy pixels, scores: (N,), labels: (N,) index into the class list

Every wrapper returns up to MAX_DET detections at a very low score threshold so that AP is
computed over the full precision-recall curve. CHECKPOINTS records the exact weights used.
"""
import numpy as np
import torch

MAX_DET = 300

CHECKPOINTS = {
    "gdino-tiny": ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    "gdino-base": ("IDEA-Research/grounding-dino-base", "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"),
    "owlv2": ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"),
    # Ultralytics weights are fetched by file name; the ultralytics version is recorded in each run's meta.json.
    "yolo-world": ("yolov8l-worldv2.pt", None),
    "yoloe": ("yoloe-11l-seg.pt", None),
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# fp16 autocast for the transformers models (GDINO, OWLv2); off by default. Turned on only if an E0
# re-run shows COCO AP within +-0.3 of fp32 (docs/e1_budget.md, option 2). Set via set_fp16().
FP16 = False


def set_fp16(on):
    global FP16
    FP16 = bool(on)


def _amp():
    return torch.autocast("cuda", dtype=torch.float16, enabled=FP16 and DEVICE == "cuda")


def _topk(boxes, scores, labels, k=MAX_DET):
    order = np.argsort(-scores)[:k]
    return boxes[order], scores[order], labels[order]


class GroundingDINO:
    """Per-class score = max sigmoid logit over that class's tokens (the standard grounding eval)."""

    # Grounding DINO accepts at most 256 text tokens, so big vocabularies are split into chunks
    # of at most MAX_TOKENS (descriptions are long: 20 classes x 14 tokens would overflow and be cut).
    MAX_TOKENS = 250

    def __init__(self, repo, rev):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(repo, revision=rev)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(repo, revision=rev).to(DEVICE).eval()

    @torch.no_grad()
    def _predict_chunk(self, image, classes):
        prompt, spans = "", []
        for c in classes:
            spans.append((len(prompt), len(prompt) + len(c)))
            prompt += c + ". "
        prompt = prompt.strip()
        inputs = self.proc(images=image, text=prompt, return_tensors="pt").to(DEVICE)
        with _amp():
            out = self.model(**inputs)
        probs = out.logits[0].float().sigmoid().cpu()  # (queries, text_len)
        offsets = self.proc.tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
        cls_scores = torch.zeros(probs.shape[0], len(classes))
        for j, (a, b) in enumerate(spans):
            tok = [i for i, (s, e) in enumerate(offsets) if e > s and s >= a and e <= b and i < probs.shape[1]]
            cls_scores[:, j] = probs[:, tok].max(dim=1).values
        w, h = image.size
        cx, cy, bw, bh = out.pred_boxes[0].float().cpu().unbind(-1)
        boxes = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], -1)
        q = cls_scores.shape[0]
        flat = cls_scores.flatten()
        return (boxes.repeat_interleave(len(classes), 0).numpy(), flat.numpy(),
                np.tile(np.arange(len(classes)), q))

    BATCH = 1  # shortcut: batching 8 prompts gave identical scores but was slower locally (52 s vs 20 s on a 4 GB GPU); GDINO is compute-bound at batch 1. Retest on a 16 GB Kaggle GPU before raising.

    @torch.no_grad()
    def predict_single(self, image, prompts):
        """Single-class mode: each prompt scored as if it were the only class (prompt "<p>."), but run as a
        batch instead of one pass per class. Same math as predict(image, [p]) per prompt (checked in tests/)."""
        w, h = image.size
        parts = []
        for i in range(0, len(prompts), self.BATCH):
            texts = [p + "." for p in prompts[i:i + self.BATCH]]
            inputs = self.proc(images=[image] * len(texts), text=texts, padding=True, return_tensors="pt").to(DEVICE)
            with _amp():
                out = self.model(**inputs)
            for k, t in enumerate(texts):
                probs = out.logits[k].float().sigmoid().cpu()
                offs = self.proc.tokenizer(t, return_offsets_mapping=True)["offset_mapping"]
                tok = [j for j, (s, e) in enumerate(offs) if e > s and e <= len(t) - 1 and j < probs.shape[1]]
                cx, cy, bw, bh = out.pred_boxes[k].float().cpu().unbind(-1)
                boxes = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], -1)
                parts.append(_topk(boxes.numpy(), probs[:, tok].max(dim=1).values.numpy(),
                                   np.full(len(boxes), i + k)))
        return tuple(np.concatenate(x) for x in zip(*parts))

    def chunks(self, classes):
        """Start indices of token-budgeted chunks: each chunk's prompt fits in MAX_TOKENS."""
        starts, used = [0], 2  # [CLS] and [SEP]
        for i, c in enumerate(classes):
            n = len(self.proc.tokenizer(c + ".", add_special_tokens=False)["input_ids"])
            if used + n > self.MAX_TOKENS and i > starts[-1]:
                starts.append(i)
                used = 2
            used += n
        return starts

    def predict(self, image, classes):
        parts, starts = [], self.chunks(classes)
        for i, j in zip(starts, starts[1:] + [len(classes)]):
            b, s, l = _topk(*self._predict_chunk(image, classes[i:j]))
            parts.append((b, s, l + i))
        return _topk(*(np.concatenate(x) for x in zip(*parts)))


class OWLv2:
    def __init__(self, repo, rev):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.proc = Owlv2Processor.from_pretrained(repo, revision=rev)
        self.model = Owlv2ForObjectDetection.from_pretrained(repo, revision=rev).to(DEVICE).eval()

    # Each query's score is a dot product with the patch embeddings; queries never interact, so one
    # pass with all prompts gives every class exactly its single-class score (checked in tests/).
    def predict_single(self, image, prompts):
        return self.predict(image, prompts, per_class=True)

    @torch.no_grad()
    def predict(self, image, classes, per_class=False):
        """per_class=False: each box keeps its best class (full-vocabulary mode).
        per_class=True: every class keeps its own top MAX_DET boxes (single-class mode in one pass)."""
        inputs = self.proc(text=[classes], images=image, return_tensors="pt").to(DEVICE)
        with _amp():
            out = self.model(**inputs)
        # OWLv2 pads the image to a square (bottom/right), so boxes are relative to the padded size.
        side = max(image.size)
        logits = out.logits[0].float().sigmoid().cpu()  # (patches, classes)
        cx, cy, bw, bh = out.pred_boxes[0].float().cpu().unbind(-1)
        boxes = (torch.stack([(cx - bw / 2), (cy - bh / 2), (cx + bw / 2), (cy + bh / 2)], -1) * side).numpy()
        if per_class:
            parts = [_topk(boxes, logits[:, j].numpy(), np.full(len(boxes), j)) for j in range(len(classes))]
            return tuple(np.concatenate(x) for x in zip(*parts))
        scores, labels = logits.max(-1)
        return _topk(boxes, scores.numpy(), labels.numpy())

    @torch.no_grad()
    def predict_exemplars(self, image, exemplars):
        """P7: image-guided detection of ONE class from k exemplar crops (PIL images).
        Runs OWLv2's image-guided head once per exemplar and averages the logits per box,
        a simple ensemble that needs no access to model internals. Labels are all 0."""
        logits, boxes = [], None
        for ex in exemplars:
            inputs = self.proc(images=image, query_images=ex, return_tensors="pt").to(DEVICE)
            with _amp():
                out = self.model.image_guided_detection(**inputs)
            logits.append(out.logits[0, :, 0].float().cpu())
            boxes = out.target_pred_boxes[0].float().cpu()
        # Image-guided logits are large (up to ~13 seen); float64 keeps sigmoid from tying top scores at 1.0.
        scores = torch.stack(logits).mean(0).double().sigmoid()
        side = max(image.size)  # same square padding as predict()
        cx, cy, bw, bh = boxes.unbind(-1)
        xyxy = torch.stack([(cx - bw / 2), (cy - bh / 2), (cx + bw / 2), (cy + bh / 2)], -1) * side
        return _topk(xyxy.numpy(), scores.numpy(), np.zeros(len(scores), dtype=int))


class Ultralytics:
    def __init__(self, weights, kind):
        from ultralytics import YOLO, YOLOE
        self.model = (YOLOE if kind == "yoloe" else YOLO)(weights)
        self.kind, self.classes = kind, None

    def predict(self, image, classes):
        if classes != self.classes:
            if self.kind == "yoloe":
                self.model.set_classes(classes, self.model.get_text_pe(classes))
            else:
                self.model.set_classes(classes)
            self.classes = list(classes)
        r = self.model.predict(image, conf=0.001, max_det=MAX_DET, verbose=False, device=DEVICE)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)


def load(name):
    repo, rev = CHECKPOINTS[name]
    if name.startswith("gdino"):
        return GroundingDINO(repo, rev)
    if name == "owlv2":
        return OWLv2(repo, rev)
    return Ultralytics(repo, name)
