# Decisions

Dated record of protocol decisions, dataset choices and any change to frozen items (with reason).

## 2026-12-09: Using teammates' Kaggle GPU quota
Kaggle quota is per account, and Kaggle's terms do not allow sharing account credentials. So teammates' API tokens are **not** copied into this repo or onto this machine. Instead, a teammate runs the same `kaggle/push.py` from their own machine with their own credentials (or Claude Code running on their machine does), and the outputs are committed to this repo. Each run's account is logged in `docs/gpu_log.md`.

## 2026-12-09: Bangladesh dataset check (nothing downloaded yet)
Checked with the Kaggle CLI (`kaggle datasets list/files/download -f`). Only class-list files were fetched. Each dataset can be attached to Kaggle kernels via `dataset_sources`, so the large image sets never need to be downloaded locally.

| Dataset | Kaggle ref | Size | License (as stated on Kaggle) | Format | Classes |
|---|---|---|---|---|---|
| RSUD20K | hasibzunair/rsud20k-bangladesh-road-scene-understanding (uploaded by a paper author) | 10.97 GB | CC BY-NC 4.0 | YOLO txt, official train/val/test | 13: person, rickshaw, rickshaw van, auto rickshaw, truck, pickup truck, private car, motorcycle, bicycle, bus, micro bus, covered van, human hauler |
| BNVD (Bangladeshi Native Vehicle Dataset) | sahabipin/bangladeshi-native-vehicle-dataset | 6.51 GB | **unknown**: must be resolved before use in a public benchmark | YOLO (data.yaml) | 17: Bicycle, Bus, Bhotbhoti, Car, CNG, Easybike, Leguna, Motorbike, MPV, Pedestrian, Pickup, PowerTiller, Rickshaw, ShoppingVan, Truck, Van, Wheelbarrow (17,326 images, 81,542 boxes, per its AnnotationsDetails.txt) |
| Poribohon-BD | hridoyyahmed/poribohon-bd (Roboflow export) | 0.35 GB | CC0 on Kaggle; Roboflow source says CC BY 4.0 (treat as CC BY 4.0) | YOLOv8, **images stretched to 640×640** | 10: bicycle, bike, bus, car, cng, easybike, leguna, rickshaw, truck, van (5,205 images) |
| DhakaAI | rifat963/dhakaai-dhaka-based-traffic-detection-dataset | 1.54 GB | GPL-2.0 (as tagged by the Kaggle uploader, not the original organisers) | Pascal VOC (to confirm) | to confirm |

**Proposed:** RSUD20K is the primary Bangladesh dataset: largest, published, official splits, clear license, and the only one with a published Grounding DINO baseline (~9 mAP). BNVD is secondary, because it is the only one with easybike, leguna and CNG labelled separately at scale; its license must be resolved first. Poribohon-BD's stretched images distort vehicle shape, which matters for an appearance study, so it is used at most as a sanity check. DhakaAI's licence provenance is unclear.
**Status:** proposal, awaiting the user's OK.

## 2026-12-09: Proposed split protocol for RSUD20K (proposal, not frozen)
RSUD20K ships official train/val/test splits. Proposal:
- `test` = official test (locked until week 6);
- `dev` = official val;
- `fewshot_pool` = a seeded sample from official train; the supervised upper bound trains on official train.

Keeping the official splits makes our numbers directly comparable to the published RSUD20K baselines. The split file lists are written to `splits/` once the audit confirms there are no cross-split near-duplicates. If there are, the duplicates are removed from dev and test, and the counts are logged.

## 2026-12-09: User decisions
- **OWLv2 16-token limit:** the user left this to Claude. Decision: every text prompt in every condition (P0–P6, C1, C2) is capped at **14 CLIP BPE tokens**, so OWLv2 never truncates and all detectors see the same text. `prompts/v1.json` will be checked by a script that rejects longer prompts. Reason: comparisons across detectors stay fair. The cost is that descriptions must be short. Report this in the paper's limitations.
- **Datasets:** the user chose to use **all three**: RSUD20K (primary), BNVD and Poribohon-BD. Conditions:
  - BNVD's license is unknown, so it stays out of any public release until that's resolved. We only ever ship conversion scripts, not data.
  - Poribohon-BD images are stretched to 640×640, so its results are reported separately and flagged as distorted. They are not pooled with the others.
  - Images may be shared across these datasets, so the audit adds a cross-dataset near-duplicate check before any split is frozen.
- **Cloud:** local only for now. The user will say when to move to the cloud.
- **P2 writers:** three people. The user and two teammates each write a full P2 set **independently**: no sharing drafts until all three are submitted. Each writer works from **training-split crops only** (CLAUDE.md §E1), so dev and test images are never seen. Descriptions must be name-free and at most 14 CLIP tokens. Analysis: run all three sets, report AP for each writer and the mean, and report the pairwise per-class AP spread as the inter-annotator check (§10.3). Claude does not write P2.

## 2026-12-09: BNVD and Poribohon-BD layouts
- **BNVD** on Kaggle is one flat folder (`ODS_New/images`, `ODS_New/labels`, 17,326 images). Its data.yaml mentions train/valid/test, but those folders are not in the upload, so **there are no official splits**. We will create seeded splits (stratified by class where possible) after the audit, then freeze them under `splits/`. Proposed ratio: 60/20/20 for fewshot_pool+train / dev / test.
- **Poribohon-BD** uses Roboflow's train/valid/test layout. We keep its official splits (valid = dev).
- `src/yolo_data.py` now detects all three layouts; a self-test on tiny fake datasets passes.

## 2026-12-09: RSUD20K classes below 50 test instances (OPEN, needs the user)
RSUD20K official test has human hauler 39, truck 29 and covered van 24 instances. Options:
1. **(Recommended)** Keep RSUD20K's official test for comparability. Report these three classes with bootstrap CIs and flag them as low-n. Make **BNVD** (Truck 3,516, Leguna 1,192 total instances; our own splits) the main evidence for these classes. Pooled cross-dataset numbers are reported only as secondary.
2. Re-split RSUD20K (pool val+test, or move whole duplicate groups from train into test). This gives more test instances, but loses comparability with published RSUD20K numbers, and moving train images risks near-duplicate leakage.
3. Drop the three classes from RSUD20K entirely. This loses truck and leguna there.

## 2026-12-09: P7 exemplar crops are tight GT boxes
OWLv2's image-guided head picks its query object inside the exemplar crop, and another object in the crop can take over (seen on a COCO image: a remote inside a cat crop became the query). For E1 P7 and E6, exemplar crops are therefore the **ground-truth box with no padding**. E5 will report how often the exemplar's query box differs from the GT object.

## 2026-12-09: Poribohon-BD re-split (PROPOSAL, awaiting the user)
The official Roboflow splits leak: 46% of test images have a near-duplicate (DINOv2 cos > 0.95) in train or valid. Proposal: pool all 5,205 images, group near-duplicates (single-linkage at 0.95), and make a **group-aware seeded split** (60/20/20 fewshot_pool+train / dev / test), so no duplicate group spans two splits. Report the official-split numbers nowhere. Bicycle (13 test instances) would be dropped from Poribohon-BD, since bicycle is well covered in RSUD20K. The same group-aware procedure would be used for BNVD's split.

## 2026-12-09: User decisions on splits
- **RSUD20K:** keep the official splits (test locked; val = dev; train = fewshot_pool and supervised training). Truck (29), human hauler (39) and covered van (24) stay, reported with bootstrap CIs and flagged as low-n; BNVD is the main evidence for these classes. *(Decided by the user.)*
- **Poribohon-BD and BNVD:** group-aware seeded 60/20/20 split (fewshot_pool+train / dev / test). Near-duplicate groups (DINOv2 cos > 0.95, single-linkage) never cross splits. Poribohon-BD's bicycle class is dropped (13 test instances). Poribohon's official splits are not used. *(Decided by the user.)*
- **Label harmonization** (human hauler = leguna? auto rickshaw = CNG? Van = rickshaw van? MPV = micro bus?): the user asked to see example images first. Pending.
- 2026-12-09: the loader now **clips boxes to the image** (1.3% of BNVD boxes extended past the border). Boxes with no area left after clipping are dropped. audit.py's out-of-bounds check therefore reports 0 from now on; the pre-clipping count (1,046) is in the BNVD audit result.
- **2026-12-09: Poribohon-BD splits FROZEN** (`splits/poribohon/`, from results/splits-poribohon_20261208-2307_fd2d06b). 5,205 images in 3,906 duplicate groups → fewshot_pool 3,158 / dev 1,050 / test 997 images; every class has ≥126 test instances. **RSUD20K splits FROZEN** as the official splits (per the user's decision).
- **2026-12-09: BNVD splits FROZEN** (`splits/bnvd/`, from results/splits-bnvd_20261208-2307_fd2d06b). 17,326 images in 15,087 duplicate groups → fewshot_pool 10,328 / dev 3,569 / test 3,429 images. Every class has ≥214 test instances (Truck 705, Leguna 238).
- **2026-12-09: Bangla names vs the OWLv2 token cap (PROPOSAL, decide at the prompts freeze).** 5 of 18 P5 names are longer than 14 CLIP tokens (motorcycle 19, microbus 18, covered van 21, power tiller 21, wheelbarrow 16), because CLIP spends ~2 tokens per Bangla character. A name can't be shortened without changing it, so the proposal is: P5 keeps the full name for every model, and **OWLv2's P5 cells for those 5 classes are reported as "truncated", not scored**. This is itself H3 evidence: the encoder cannot even read the full local name.
- 2026-12-09: P5 for "rickshaw van" and "shopping van" is the same string (ভ্যান). In full-vocabulary mode they collide. Resolve once the meaning of BNVD "ShoppingVan" is confirmed (label-pair sheet).
- **2026-12-09: P3 model choice (PROPOSAL).** Generate P3 with Qwen2.5-VL-7B-Instruct in text-only mode. It is already listed for E6, so P3 adds no new model. Fixed protocol in `prompts/p3_protocol.md` (to be written).
- 2026-12-09: in full-vocabulary mode, a class without the condition falls back to its P0 and is not scored (so C1 renames only the familiar classes, as in CLAUDE.md's C1 definition).
- **2026-12-09: User APPROVED the E1 cost cut** (docs/e1_budget.md, options 1+2+3):
  1. **Frozen dev subset**: 400 images per dataset, fixed seed, stratified so every class keeps ≥50 instances, or all of its dev instances if it has fewer. E1/E2 development runs on these subsets; final test numbers (week 6) use the full test splits.
  2. **fp16 autocast** for GDINO and OWLv2. Validated on E0: all within ±0.3 AP (results/e0-fp16_20261209-0221_71f00a4).
  3. **Grounding DINO single-class mode only for P0, P2, P5, C1**; all other conditions run GDINO full-vocabulary only. OWLv2, YOLO-World and YOLOE run every condition in both modes.
- **2026-12-09: User APPROVED the supervised upper-bound runs** (~8.6 GPU-h): YOLO11m, 50 epochs, imgsz 640. RSUD20K trains on `splits/rsud20k/train_dedup.txt` (7,936 images); BNVD and Poribohon train on their fewshot_pools. All are scored on dev with the shared evaluator.
- **2026-12-09: Label harmonization decided by the user** after viewing the crop sheet: human hauler (RSUD20K) = leguna; auto rickshaw (RSUD20K) = CNG; rickshaw van (RSUD20K) = Van (BNVD, Poribohon); micro bus (RSUD20K) = MPV (BNVD). BNVD ShoppingVan = a street vendor's cart (van-gari), kept as its own class "shopping van". `configs/label_map.json` updated (no undecided pairs left). Caveats seen on the sheet, for E5: some RSUD20K "human hauler" boxes are white closed vans, and some "micro bus" boxes look like SUVs.
- **2026-12-09: User APPROVED the ~16 GB download of Qwen2.5-VL-7B-Instruct on Kaggle** (for P3; the same model serves E6). Downloaded inside the Kaggle kernel only, never to the laptop.
- **2026-12-09: PROPOSAL (awaiting user), P3 protocol length wording.** v0 asked for "at most 12 words" while the check allows ≤14 CLIP tokens; 7/18 classes produced no valid P3, 26/33 failures being length only. Proposal: change the instruction to "one noun phrase of at most 8 words, without commas", keep everything else (model, revision, decoding, retries, check), rerun once, and report v0 alongside. Chosen to make the instruction and the check agree, not from looking at description quality.
- **2026-12-09: User APPROVED the P3 length-wording fix** (proposal above): instruction now "at most 8 words, without commas"; one rerun; v0 is kept and reported.
- **2026-12-09: Indian dataset survey for E4** (web check by a subagent, key facts re-verified via the Hugging Face API). Nothing over 60 MB downloaded.
  - **BMD-45** (`iisc-aim/BMD-45`, revision 3e3f6a0b4834d282890c34986216c487914c5dff): not gated, **CC BY 4.0**, COCO JSON, 2D boxes, 1920×1080 PNG stored as individual files (≈153 GB total, so subsets can be fetched per image). Annotations downloaded to data/bmd45/ (gitignored): train 35,792 images / 373,132 boxes, val 10,194 / 106,404, 13 classes (Two-wheeler, Three-wheeler, Hatchback, Sedan, LCV, SUV, Bus, Truck, MUV, Bicycle, Tempo-traveller, Van, Mini-bus). Test labels are withheld, so val would serve as our locked test. No rickshaw, e-rickshaw, leguna or pedal van: in the 2×2, India covers Three-wheeler (≈ CNG/auto rickshaw), bus, truck and the familiar classes, plus Tempo-traveller/LCV.
  - **Indi2Go** (`smlab-niser/indi2go`): best class overlap (autorickshaw, e-rickshaw, cycle rickshaw, minibus, vendor/push carts) and published OWLv2/GDINO name-prompt baselines, but **gated (Hugging Face login + accepting conditions)**, CC BY-NC-SA 4.0, ~620 GiB in per-scene archives, and its imagery's final release depends on a pending privacy review.
  - **IDD**: official download behind a site form (account need unverified), license unknown, only "autorickshaw" as a regional class. **DriveIndia**: only auto-rickshaw regional; terms unclear.
  - Recommendation: BMD-45. Awaiting the user's choice and OK on the image-subset download size.
  - Note: BMD-45's Grounding DINO zero-shot figure is reported as "0.13 mAP@50:95" on a 3,000-image reference set (not val) next to other baselines of 0.46/0.39, so it is a fraction (≈13 mAP). Cite it as such.
- **2026-12-09: User APPROVED BMD-45 for E4** and a ~3,400-image subset (~11 GB estimated), fetched inside Kaggle jobs only, never to the laptop.

## 2026-12-10: Appearance axis uses a borderline group (user decision)
The user chose "borderline group" over a hard 75% cut, before any E1 numbers exist. Rule: the share of a class's crops whose DINOv2 kNN vote goes to its own COCO counterpart, lowest over that country's datasets: **≥0.80 familiar, 0.70–0.80 borderline, <0.70 or no counterpart unfamiliar**. Borderline classes are reported separately in E2 and not counted in either appearance cell. Computed by `src/appearance_cells.py`; output [results/appearance-cells_e1d5a7d/cells.csv](../results/appearance-cells_e1d5a7d/cells.csv). The rule freezes with the taxonomy.
- 2026-12-10, follow-up (user decision): **microbus counts as car** for the appearance axis, because 88–94% of its crops vote car. It moves to familiar appearance in both countries (Bangladesh 0.935, India 0.871 via BMD-45 "Van", whose microbus label is still a draft). New output: [results/appearance-cells_e862da9/cells.csv](../results/appearance-cells_e862da9/cells.csv); it replaces appearance-cells_e1d5a7d, which is kept.

## 2026-12-10: P2 writers with a single-member group (user decision)
The user is the only group member, so the planned three group writers are not available. **Decision: the user writes one P2 set and one volunteer from outside the group writes a second set independently**, from the same crop kits (`p2_kit/`, fewshot_pool images only), without seeing the user's set. Both sets are reported, and their AP difference is the inter-writer check (CLAUDE.md §10.3). The volunteer is credited in the acknowledgements, not as an author, unless the user decides otherwise.

## 2026-12-23: P2 guide corrected, two writer packages built
- `docs/P2_WRITERS.md` now says two writers, and its example no longer resembles a real class. The old example ("small green three-wheeled vehicle with a metal cage cabin") effectively described a CNG and would have primed writers. The rules also now ban AI tools.
- `p2_kit/p2_writer_A.zip` and `p2_writer_B.zip` (gitignored, identical content) hold both kits plus the guide. The checker was tested on dummy files for both templates.
- The user asked for two people to write P2. Recommended: both from outside the project, because the user has already seen the CNG example and the P3 outputs. To be confirmed by the user; the 2026-12-10 plan (user + one volunteer) stands until then.
- **Confirmed by the user (2026-12-23): the P2 writers are the user (package A) and one outside volunteer (package B).** Limitation to report: the user had already seen the old CNG example (also printed in the course proposal) and may have seen P3 outputs, so the user's set is not fully blind, above all for auto rickshaw. Report both sets separately, never only the average.

## 2026-12-23: P2 collected through a private website (user request)
`p2_site/` (Next.js) replaces hand-editing the JSON templates. Same crops and same rules as the zip kits; its token and name checks matched the Python checker on 1,503/1,503 test strings. Its example is a helicopter, which is not a study class. All pages and images need a private key because BNVD's licence is unknown; the site is to be deleted after collection. Writers should both use the site, so both see the same instructions.

## 2026-12-24: P2 written by two AI models instead of people (user decision)
The user has no time left for the human writers and asked for two different models to write P2. This replaces the 2026-12-10 and 2026-12-23 plans and departs from CLAUDE.md §6 ("two of the group members write P2").
- **Writers:** `opus` (Claude Opus) and `sonnet` (Claude Sonnet), each a fresh Claude Code subagent that had not seen this conversation. Exact model builds are not exposed to us; aliases and date are recorded. Both are Anthropic models, so they are less independent than two people or two vendors.
- **Input:** one contact sheet per class (up to 12 crops, all from training splits), named obj01–obj18 in shuffled order. No class names were given, the instruction was identical, and vehicle-type words were banned. Both reported seeing no project files.
- **Length retry:** `opus` was 1 token over on two classes (shopping van, leguna) and rewrote them itself, told only which rule failed. No text was edited by hand or chosen by us. Files: `prompts/p2_drafts/opus.json`, `sonnet.json`; both pass `p2_kit.py check`.
- **How to report it:** P2 is "model-written from images", **never "human-written"**. P3 stays "model-written from the name, no images". The two P2 sets are reported separately; their AP difference measures writer-model variation, not human inter-annotator agreement (CLAUDE.md §10.3 is therefore not met; a human set can be added later as v2 through `p2_site/`).
- `opus` noted that the sheets for microbus, CNG and leguna are visibly mixed (label noise), so those texts are less certain.

## 2026-12-24: E1 runner changes before the freeze
- **Bug fixed:** OWLv2 crashed on text over 16 tokens (Bangla P5, some P4). It now truncates, as the P5 proposal of 2026-12-09 assumed. Truncated OWLv2 P4/P5 cells must be marked in every table.
- **P7 added** (`src/e1_exemplars.py`): OWLv2 exemplars, k = 1 and 5, 3 seeds, crops from the few-shot pool only. YOLOE visual prompts are not wrapped yet, so P7 covers OWLv2 only.
- **Two jobs per Kaggle session** (`src/run_e1.py`), one per T4. Bootstrap CIs are computed afterwards on a CPU from the saved predictions, so they use no GPU quota.

## 2026-12-24: Proposed name-familiarity rule (for the freeze review)
Familiar name = P0 occurs at least 100 times in CC3M (3.3M captions). The cut falls in an empty gap for Bangladesh: every P0 name has either ≥385 occurrences (rickshaw 385, wheelbarrow 413, pickup truck 499, then thousands) or ≤3 (CNG 3, covered van 1, all others 0).

## 2026-12-25: FREEZE for Bangladesh (approved by the user: "Freeze and run")
- **Frozen before any E1 number existed:** `prompts/v1.json`, the final Bangladesh 2×2 and both axis rules in `docs/class_taxonomy.md`, and the Bangladesh blocks of `configs/label_map.json`. `prompts/v1_draft.json` is kept as history. The 4-image smoke tests (2026-12-24) only checked that the code runs; their AP values were not used.
- **Metrics frozen as coded** in `src/e2_decompose.py`: lexical gain, P2 gain, residual gap, lexical share. Truncated OWLv2 P4/P5 cells never count as "best".
- **E1 GPU time approved:** up to about 20 session-hours for the three Bangladesh dev subsets. Estimate from the smoke timings: about 15 h.
- Predictions keep the 100 best detections per image and class, which is all COCO scoring reads. They stay local and on Kaggle (gitignored: large); metrics are committed.
- Not frozen: everything for India (E4).

## 2026-12-25: P7 extended to YOLOE (user-approved)
- CLAUDE.md section 6 lists YOLOE visual prompts under P7, but v1 ran OWLv2 only. The user approved adding YOLOE after seeing the v1 dev results. No prompt, class, split or exemplar changes: YOLOE gets the same exemplar boxes (same picks, k and seeds).
- **Input differs by design:** OWLv2 embeds the crop; YOLOE needs the whole source image plus the box. For k = 5, YOLOE averages the five normalised embeddings, OWLv2 averages the logits.
- **Reporting:** the first E2 tables (OWLv2-only P7) stay as they are. New E2 folders include YOLOE P7, which gives YOLOE more name-free prompts to pick the best from, so its lexical gain can only stay equal or rise.
- `tests/test_yoloe_exemplars.py`: k = 1 equals Ultralytics' own reference-image prediction.
