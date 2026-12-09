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

## E0 results (2026-12-09)
| Model | AP, N=50 | AP, N=500 | Published | Δ (N=500 − published) |
|---|---|---|---|---|
| Grounding DINO Tiny | 55.80 | 50.92 | 48.4 | +2.5 |
| Grounding DINO Base | 67.56 | 57.98 | 56.7 (trained on COCO) | +1.3 |
| OWLv2 B/16 ens. | 59.36 | 48.22 | none | n/a |
| YOLO-World v2-L | 53.48 | 46.34 | 45.8 | +0.5 |
| YOLOE-11L | 51.29 | 41.53 | none | n/a |

Sources: [results/e0-coco_20261208-2043_c2590ad/metrics.csv](../results/e0-coco_20261208-2043_c2590ad/metrics.csv) (N=50) and [results/e0-coco_20261208-2051_faaf4d8/metrics.csv](../results/e0-coco_20261208-2051_faaf4d8/metrics.csv) (N=500, seed 0). Kaggle Tesla T4.

**Verdict: wrappers pass E0.** All three models with a published zero-shot COCO number land within +0.5 to +2.5 AP of it at N=500. The N=50 sample was easier than average (every model was 5–11 AP high). Grounding DINO's slight excess may come from our 20-class prompt chunks: a smaller vocabulary per prompt is known to raise AP (aerial OVD paper, 2601.22164). OWLv2 and YOLOE are in a plausible range but have no published COCO number to check against.

## Re-run 2026-12-09 (after token-budget chunking), fp32 vs fp16, Tesla T4
| Model | fp32 AP | fp16 AP |
|---|---|---|
| gdino-tiny | 51.38 | 51.40 |
| gdino-base | 58.28 | 58.24 |
| owlv2 | 48.22 | 48.34 |
Source: results/e0-fp16_20261209-0221_71f00a4. GDINO fp32 is 0.3–0.5 above the first E0 run (chunking change; see RESEARCH_LOG iteration 14).
