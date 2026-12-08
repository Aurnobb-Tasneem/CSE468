# E0 reference numbers (published COCO val2017 box AP)

Checked 2026-12-09 from the sources listed below. These are what E0 compares against. N=50 images is a small sample, so expect a few points of noise.

| Model (our checkpoint) | Published COCO AP | Zero-shot on COCO? | Source |
|---|---|---|---|
| Grounding DINO Tiny (IDEA-Research/grounding-dino-tiny) | 48.4 (README's COCO-eval section says 48.5) | yes (O365, GoldG, Cap4M) | github.com/IDEA-Research/GroundingDINO, Checkpoints table, row GroundingDINO-T |
| Grounding DINO Base (IDEA-Research/grounding-dino-base) | 56.7 | **no**: training data includes COCO | same table, row GroundingDINO-B |
| OWLv2 B/16 ensemble | **no published COCO AP** (LVIS only: AP 43.9, APr 40.5) | n/a | github.com/google-research/scenic/tree/main/scenic/projects/owl_vit, Pretrained checkpoints table |
| YOLO-World v2 L (yolov8l-worldv2.pt) | 45.8 | yes, per the Ultralytics docs | docs.ultralytics.com/models/yolo-world, "Zero-shot Transfer on COCO Dataset" |
| YOLOE-11L (yoloe-11l-seg.pt) | **no published COCO AP** (LVIS text-prompt mAP 35.2) | n/a | docs.ultralytics.com/models/yoloe, LVIS table |

Caveats:
- The Hugging Face model cards for both Grounding DINO checkpoints say "52.5 AP on COCO zero-shot" without naming a checkpoint. We use the README table instead.
- For OWLv2 and YOLOE, E0 can only check that AP is in a plausible range. A stronger check is to compare our wrapper's boxes against each library's own reference pipeline on the same images (to do).
- Grounding DINO Base saw COCO (and RefCOCO) in training. That does not affect the regional experiments, but its COCO number is not zero-shot.
