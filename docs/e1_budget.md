# E1 GPU budget (2026-12-09), from measured timings

Source: [results/e1-timing_20261209-0008_7d47e0f/](../results/e1-timing_20261209-0008_7d47e0f/) (50 RSUD20K **train** images, P0+P1, single-class mode, Kaggle GPU; the whole kernel took ≤1.49 GPU-h including setup).

| Model | s per image per condition (13 classes, single mode) | s per prompt pass |
|---|---|---|
| Grounding DINO Tiny | 7.7 | 0.59 |
| Grounding DINO Base | 10.1 | 0.78 |
| OWLv2 | 0.95 (all classes in one pass) | — |
| YOLO-World v2-L | 2.15 | 0.17 |
| YOLOE-11L | 1.1 | 0.085 |

**Work per image (RSUD20K, 13 classes), single-class mode, identical (class, prompt) pairs counted once:** about 145 prompt passes. That's P0 13, P1 ~8 new, P2 3×13, P3 12, P4 3×13, P5 13, P6 ~17, C1 4. C2 equals the P2 writers' text for the familiar classes, so it adds nothing in single mode.

**Estimate for the full RSUD20K dev split (1,004 images), all 5 models:**
- single mode ≈ GDINO-T 24 h + GDINO-B 31 h + OWLv2 3 h + YOLO-World 7 h + YOLOE 3.4 h ≈ **68 GPU-h**;
- full-vocabulary mode ≈ **12 GPU-h**;
- total ≈ **80 GPU-h** for one dataset. BNVD dev has 3,569 images (3.5× more).

**This does not fit the ~30 GPU-h/week quota.** 80% of the cost is Grounding DINO's single-class mode: it fuses text into the image encoder, so every class needs its own pass. Batching passes gives the same scores but no speed-up (it is compute-bound).

## Options (user decision)
1. **Frozen dev subset:** e.g. 400 images per dataset, sampled with a fixed seed and stratified so every class keeps ≥50 instances. Cuts cost about 2.5× (RSUD20K) and 9× (BNVD). Final test numbers in week 6 still use the full test split.
2. **fp16 inference** for GDINO and OWLv2 (~1.5–2×). Re-run E0 first; accept only if every model's COCO AP stays within ±0.3 of the fp32 E0 numbers.
3. **Restrict Grounding DINO's single-class mode** to the core conditions (P0, P2, P5, C1). All other conditions get GDINO full-vocabulary only, and every condition still runs single-class on OWLv2, YOLO-World and YOLOE.

Options 1+2+3 together: roughly 12–15 GPU-h for RSUD20K dev and a similar amount for BNVD dev, about one week of quota for Bangladesh E1.

# Supervised upper bound budget (measured 2026-12-09)
Source: [results/sup-timing_20261209-0221_71f00a4/](../results/sup-timing_20261209-0221_71f00a4/) (≤0.95 GPU-h incl. setup): YOLO11m, imgsz 640, batch 16, Tesla T4. **One epoch on all 18,681 RSUD20K train images = 537 s.** The 1-epoch dev numbers are NOT results.

Cross-check of our evaluator vs Ultralytics on this model (13 classes): mean |ΔAP| = 1.0, max 3.5 (covered van, n_gt = 40). Expected protocol differences (100 vs 300 detections/image, interpolation, letterboxing); no pipeline bug.

| Dataset (training images) | s/epoch (scaled from RSUD20K) | 50 epochs | 30 epochs |
|---|---|---|---|
| RSUD20K train (18,681) | 537 measured | ≈7.5 h | ≈4.5 h |
| RSUD20K train, one image per duplicate group (≈7,936) | ≈228 | ≈3.2 h | ≈1.9 h |
| BNVD fewshot_pool (10,328) | ≈297 | ≈4.1 h | ≈2.5 h |
| Poribohon fewshot_pool (3,158) | ≈91 | ≈1.3 h | ≈0.8 h |

**Proposal (user decision):** train RSUD20K on one image per duplicate group. It is ~58% redundant, so this costs little accuracy and makes the upper bound match the de-duplicated few-shot pool. Use 50 epochs everywhere: about 8.6 GPU-h for all three datasets. Each run is over 2 GPU-h except Poribohon's, so each needs an OK.
