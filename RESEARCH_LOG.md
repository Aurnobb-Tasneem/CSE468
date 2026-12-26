# Research log

Dated entries: what ran, results (with links to result files), interpretation, open questions, next steps.

## 2026-12-09 (Week 1, day 1)

**What ran**
- Environment check. Local machine: Python 3.13.14, NVIDIA GTX 1650 Ti (4 GB; development only, heavy runs go to Kaggle), git 2.49, Kaggle CLI 2.2.5. `kaggle kernels list --mine` works; credentials are in `~/.kaggle/access_token` (new token format), so there's no `kaggle.json`. Kaggle account: aurnobb.
- Created the repo layout from CLAUDE.md §3, `.gitignore` (credentials, data, weights) and `requirements.txt` (pinned to the latest PyPI versions on 2026-12-09).

- Bangladesh dataset check with the Kaggle CLI (class lists and licenses only, no images downloaded). Full table in `docs/decisions.md`. RSUD20K (11 GB, CC BY-NC 4.0, 13 classes), BNVD (6.5 GB, license unknown, 17 classes incl. CNG/easybike/leguna), Poribohon-BD (0.35 GB, CC BY 4.0, images stretched to 640×640), DhakaAI (1.5 GB, GPL-2.0 per uploader; class list not confirmed: the file listing tool split names with spaces).
- Draft harmonized taxonomy and provisional 2×2 in `docs/class_taxonomy.md` (not frozen).

**Results:** none yet (no experiments run).

**Interpretation:** RSUD20K is the natural primary dataset. BNVD is the only large source that labels easybike and leguna separately from CNG, but its license is unknown, which blocks it from the public benchmark until resolved.

**Open questions**
- Kaggle weekly GPU quota: still to be checked (it isn't exposed in the CLI; check kaggle.com/me/account).
- Teammates' GPU quota: how to use it without sharing credentials (see `docs/decisions.md`).

**Next steps:** verify the Bangladesh datasets, then draft the 2×2 assignment.

## 2026-12-09 (Week 1, iteration 2)

**What ran**
- `src/tokenizer_check.py` (CPU, local) → [results/tokenizer_check/tokens.csv](results/tokenizer_check/tokens.csv). Tokenizers: Grounding DINO's BERT-uncased and OWLv2's CLIP BPE, revisions pinned in the script.
- Wrote `src/models.py` (wrappers: Grounding DINO T/B, OWLv2, YOLO-World v2-L, YOLOE-11L), `src/e0_coco.py` (E0) and `kaggle/push.py` (bundles src/ + commit hash into a Kaggle kernel, polls, downloads, logs GPU time).
- Published E0 reference numbers collected in `docs/e0_reference.md`. Only GDINO-T (48.4) and YOLO-World v2-L (45.8) have usable zero-shot COCO references. GDINO-B (56.7) was trained on COCO. OWLv2 and YOLOE have no published COCO AP.
- E0 pushed to Kaggle (kernel `aurnobb/cse468-e0-coco`). The first push failed because of a username-parsing bug in push.py, fixed in c2590ad.

**Results (tokenizer check)**
1. **Contradicts the CLAUDE.md expectation:** Grounding DINO's BERT tokenizer does **not** map Bangla to [UNK]. 0 of 11 Bangla strings produced an unknown token. It splits Bangla into single characters (e.g. সিএনজি → স ##ি ##এ ##ন ##জ ##ি, 6 tokens). CLIP BPE (OWLv2, and likely YOLO-World and YOLOE) splits Bangla into raw UTF-8 byte pieces, about 2 tokens per character (সিএনজি → 12 tokens). So H3 should be framed as "tokenized to characters or bytes, with no word-level unit", not "unknown tokens".
2. **OWLv2's text encoder accepts at most 16 tokens** (model_max_length = 16, including start/end tokens). The Bangla word for motorcycle already takes 19 CLIP tokens. Any P2/P3/P4 description longer than about 14 CLIP tokens will be **truncated** for OWLv2. This is a protocol issue that must be settled before prompts v1 are frozen and before teammates write P2.
3. "CNG" is a single CLIP token (`cng`), while BERT splits it (`cn ##g`). "easybike" → `easy bike` (CLIP) / `easy ##bi ##ke` (BERT). Sub-token counts of local names are low (1–5), so token count alone will not separate familiar from unfamiliar names. The corpus-frequency and embedding-similarity proxies will be needed.

**Open questions**
- How to handle OWLv2's 16-token limit: cap all descriptions at about 14 CLIP tokens for every model (fair comparison), or allow longer descriptions and report OWLv2 truncation as a limitation?
- Bangla spellings in the probe list need a native-speaker check before they become P5 prompts.

**Next steps:** read E0 results; if wrappers match references, start the familiarity proxies and the RSUD20K loader.

## 2026-12-09 (Week 1, iteration 3)

**What ran**
- `src/name_freq.py` on a Kaggle CPU kernel → [results/name-freq_20261208-2126_575abc5/name_freq.csv](results/name-freq_20261208-2126_575abc5/name_freq.csv). Table and observations in `docs/class_taxonomy.md`.
- First novelty check → `docs/related_work.md`. No high overlap. It also found that CLAUDE.md misstates RSUD20K's ~9 mAP (pseudo-label training, not zero-shot) and DhakaSense (no OVD experiments).
- `kaggle/push.py` hardened: CPU mode, waits for a free GPU slot (Kaggle allows 2 concurrent GPU sessions), detects failed pushes.
- P2 writing kit (`src/p2_kit.py`): training-split crops plus a checker (≤14 CLIP tokens, no own-name words); self-tested.

**Results**
- Caption frequency separates names sharply. Familiar names: car 53,744, bus 6,823, motorcycle 4,833 in CC3M. Local names: cng 3, leguna 0, easybike 0, human hauler 0, the same as the nonce words.
- "microbus" (0) and "covered van" (1) are unfamiliar names for vehicles that may look globally familiar. They are candidates for the unfamiliar-name / familiar-appearance cell (pending the appearance proxy).

**Interpretation:** the lexical axis of the 2×2 is measurable and wide, a precondition for H1/H2.

**Next steps:** E0 at N=500, RSUD20K audit, P2 crops (all still running); appearance-familiarity proxy (DINOv2 crop similarity to COCO classes) once a GPU slot is free.

## 2026-12-09 (Week 1, iteration 3, continued): E0 passed
- E0 at N=500 COCO val2017 images ([results/e0-coco_20261208-2051_faaf4d8/metrics.csv](results/e0-coco_20261208-2051_faaf4d8/metrics.csv), commit faaf4d8, ≤0.81 GPU-h).
  - AP: GDINO-T 50.92 (published 48.4), GDINO-B 57.98 (56.7, saw COCO), YOLO-World v2-L 46.34 (45.8), OWLv2 48.22 and YOLOE-11L 41.53 (no published COCO AP).
  - The N=50 run was 5–11 AP high on every model, so that sample was easy. At N=500 the three checkable models are within +0.5 to +2.5 AP of their published numbers.
- **Week 1 exit criterion "E0 matches published numbers" is met.** Details in `docs/e0_reference.md`.
- GPU used so far: about 0.94 h (upper bound, wall time incl. queueing).

## 2026-12-09 (Week 1, iteration 4): RSUD20K audit
**What ran:** `src/audit.py` on RSUD20K ([results/audit-rsud20k_20261208-2052_78d7480/](results/audit-rsud20k_20261208-2052_78d7480/), commit 78d7480, ≤1.10 GPU-h wall time). DINOv2-base CLS embeddings for all 20,334 images, cosine > 0.95.

**Results**
- Images / instances: train 18,681 / 118,810; val 1,004 / 7,385; test 649 / 3,805.
- **Cross-split near-duplicates: 0.** The official splits do not leak into each other at cos > 0.95.
- Within-split near-duplicate pairs: train 144,310; val 278; test 136. Single-linkage groups give about 7,936 effectively unique train images (of 18,681), about 830 val (of 1,004) and about 551 test (of 649). **Train is heavily redundant** (it looks like video frames), so few-shot sampling must draw at most one image per duplicate group, or k-shot "examples" will be near-copies.
- Label checks: 0 degenerate boxes, 0 out-of-bounds boxes, 0 exact duplicate boxes, 0 malformed lines, 0 images without a label file, in every split. (These are format checks only; semantic label errors need a visual check.)
- Test instances per class: rickshaw 1,129, person 844, motorcycle 509, private car 543, auto rickshaw 228, bicycle 121, micro bus 105, bus 86, rickshaw van 83, pickup truck 65, **human hauler 39, truck 29, covered van 24**.

**Problem (needs the user's decision):** CLAUDE.md §4 says drop or merge classes with fewer than ~50 test instances. Three RSUD20K classes fall below that. Two of them are central to the 2×2: truck (familiar name, unfamiliar appearance) and human hauler/leguna (unfamiliar name, unfamiliar appearance). Options are in `docs/decisions.md`.

**Next steps:** P2 crops and appearance proxy (running); BNVD and Poribohon-BD audits (queued).

## 2026-12-09 (Week 1, iteration 5)
- **Local env:** created `.venv-ml`, a new venv on python.org Python 3.13.14.
  - torch 2.14.1+cu130 and torchvision 0.29.1+cu130 come from the official PyTorch index (2.15 has no CUDA wheel yet); everything else comes from PyPI at the pinned versions.
  - CUDA works on the GTX 1650 Ti. Full freeze in `docs/env_lock_local.txt`; `requirements.txt` updated.
- **Appearance proxy v1** ([results/appearance-rsud20k_20261208-2133_9a3a8c0/appearance_sim.csv](results/appearance-rsud20k_20261208-2133_9a3a8c0/appearance_sim.csv)): DINOv2 and CLIP disagree (ρ = 0.27, p = 0.36). DINOv2 ranks the local vehicles least COCO-like, but the proxy is not reliable enough to assign appearance cells. A v2 design is in `docs/class_taxonomy.md`. **Negative result, reported as such.**
- **Local smoke test:** E0 on 5 COCO images with OWLv2 + YOLO-World runs on the local GPU (`.venv-ml`). It only confirms the env works; 5-image AP means nothing.
- **P2 crop duplicate cutoff calibrated locally:** DINOv2 cosine on the 156 first-run crops. Same-vehicle pairs (checked by eye) scored 0.79–0.96; different vehicles reached 0.81. Set `DUP_COS = 0.78` (it may drop a few distinct crops, which is harmless). The crop job is re-running on Kaggle CPU.

## 2026-12-09 (Week 1, iteration 6): demo and P7
- **P7 (OWLv2 image-exemplar prompting)** added to `src/models.py` (`predict_exemplars`; k exemplars → logits averaged per box; float64 sigmoid avoids tied top scores).
- **Protocol finding for P7:** OWLv2 picks its own query object inside the exemplar crop. On a COCO test image, a cat crop that also contained part of a TV remote made the remote the query: both remotes scored logit ~11, the cats ~4 and ~3. A clean crop of the cat's body ranked both cats first. In crowded Dhaka traffic, exemplar crops will often contain other vehicles or people, so **P7 crops must be tight GT boxes (no padding)**, and E5 should check for query hijacking. Logged in `docs/decisions.md`.
- **Observation for E5:** the description "small furry animal with pointed ears" made OWLv2 box only an ear. Descriptions can ground to a part noun inside them. (One image only; an anecdote, not a finding.)
- **Course demo** `demo/app.py` (Gradio): P0 / P2 / P7 side by side; detector choice for P0/P2; P2 text is typed by the user, so no prompts written by Claude are shipped. Tested by calling the detect function directly with all three detectors, and by launching the UI locally (renders, HTTP 200).
- **README.md** written (project summary, demo setup for laptop GPU/CPU and Colab, repo map, data licenses, AI-assistance note).

## 2026-12-09 (Week 1, iteration 7): Poribohon-BD audit
**What ran:** `src/audit.py` on Poribohon-BD ([results/audit-poribohon_20261208-2159_f7705e1/](results/audit-poribohon_20261208-2159_f7705e1/), commit f7705e1, ≤0.49 GPU-h).

**Results**
- Images / instances: train 3,643 / 9,204; valid 1,044 / 2,723; test 518 / 1,419.
- **The official splits leak.** Near-duplicate pairs (cos > 0.95) across splits: train–test 187, train–valid 375, valid–test 60. **238 of 518 test images (46%)** and 415 of 1,044 valid images have a near-copy in another split.
- Label checks: 1 exact duplicate box (valid); otherwise clean.
- Test instances per class: car 259, rickshaw 256, bike 179, cng 150, van 142, truck 129, easybike 123, bus 105, leguna 63, **bicycle 13** (below 50).

**Interpretation:** Poribohon-BD's Roboflow splits cannot be used as-is. Leakage inflates the supervised upper bound and few-shot results, and dev/test overlap would let prompt tuning on dev leak into test. Proposal in `docs/decisions.md`: a group-aware re-split.

## 2026-12-09 (Week 1, iteration 8): BNVD audit
**What ran:** `src/audit.py` on BNVD ([results/audit-bnvd_20261208-2158_f7705e1/](results/audit-bnvd_20261208-2158_f7705e1/), commit f7705e1, ≤1.11 GPU-h).

**Results**
- 17,326 images and 81,542 boxes. **This matches BNVD's own AnnotationsDetails.txt exactly**, an independent check that the loader reads this layout correctly.
- Instances: Rickshaw 11,459; Car 10,617; Pedestrian 10,581; CNG 10,526; Motorbike 7,687; Bus 6,093; Easybike 4,085; Truck 3,516; MPV 3,177; Bicycle 3,094; Van 2,716; Pickup 2,091; PowerTiller 1,409; Leguna 1,192; ShoppingVan 1,150; Bhotbhoti 1,077; Wheelbarrow 1,072.
- Near-duplicates: 5,590 pairs; 2,979 images in 740 groups, so about 15,087 effectively unique images. Much less redundant than RSUD20K's train split.
- Label checks: **1,046 boxes (1.3%) extend more than 1 px outside the image**; 0 duplicate boxes, 0 malformed lines. Out-of-bounds boxes will be clipped to the image in the loader (logged in decisions.md).

**Interpretation:** BNVD's 20% test split will hold roughly 240 Leguna and 700 Truck instances, well above 50. That supports the user's decision to make BNVD the main evidence for the classes RSUD20K is short on.

## 2026-12-09 (Week 1, iteration 9): splits, statistics code, P2 kit
- **Statistics code** `src/evaluate.py`: per-class AP, image-level bootstrap 95% CIs, paired bootstrap tests. Self-test `tests/test_evaluate.py`: our AP equals pycocotools' AP exactly on synthetic data (46.962 vs 46.962), and CIs and paired tests behave as expected.
- **Splits frozen:** Poribohon-BD group-aware 60/20/20 (`splits/poribohon/`; ≥126 test instances per class; no duplicate group spans splits, asserted in code). RSUD20K uses its official splits. BNVD is still running.
- **P2 kit shipped to the user** (`p2_kit/p2_kit_rsud20k.zip`, gitignored): 12 RSUD20K training crops per class (dark crops and DINOv2 near-copies filtered), `template.json` and `docs/P2_WRITERS.md`. One glare crop (auto rickshaw) still slipped past the darkness filter; writers can ignore it.
- **BNVD splits frozen** (`splits/bnvd/`): 10,328 / 3,569 / 3,429 images; every class ≥214 test instances (Truck 705, Leguna 238), so BNVD can carry the classes RSUD20K is short on, as the user decided. **All three Bangladesh datasets now have frozen splits.**

## 2026-12-09 (Week 1, iteration 10): E1 runner, prompts v1 draft, two evaluation bugs fixed
- **Label-pair sheet sent to the user** (9 training crops per label: RSUD20K human hauler / auto rickshaw / rickshaw van / micro bus vs BNVD and Poribohon equivalents, plus BNVD ShoppingVan). Waiting for the user's call; `configs/label_map.json` marks the undecided pairs with "?".
- **prompts/v1_draft.json** (NOT frozen): P0, P1, P5, P6, C1 drafted by Claude Code (names and categories only). P2/C2 come from the three human writers; P3 from a fixed LLM protocol; P4 is built mechanically. `src/check_prompts.py` checks the 14-token cap: **5 of 18 Bangla names exceed it** (proposal in decisions.md).
- **E1 runner** `src/e1_prompts.py`: single-class and full-vocabulary modes, P6/P2 expansion into sub-conditions, label mapping, gzipped predictions, per-class AP with bootstrap CIs, meta.json.
- **Model wrapper fixes:**
  - Grounding DINO chunks are now sized by tokens (≤250), not 20 classes. With 14-token descriptions, 20 classes would have overflowed the 256-token limit and been cut silently.
  - OWLv2 single-class mode runs in one pass (queries are independent; verified equal to prompting each class alone).
- **BUG FOUND AND FIXED in `src/evaluate.py`:** pycocotools marks matches by GT id and treats id 0 as unmatched, so the first box in our 0-based loaders could never count as a true positive. Fixed by renumbering GT ids from 1 inside evaluate; regression test added. The earlier synthetic test passed only because pycocotools has the same blind spot. **No reported number was affected:** E0 uses official COCO ids (≥1), and evaluate.py had not been used for any result yet.
- Local end-to-end check `tests/test_e1_local.py`: on a real car crop labelled with OWLv2's own top box, car P0 AP = 100 for OWLv2 (single and full) and YOLO-World. That confirms box formats and the label mapping end to end (fake data, not a result).

## 2026-12-09 (Week 1, iteration 11): appearance proxy v2, supervised upper-bound script
- **Appearance proxy v2** (`src/appearance_sim.py`):
  - kNN score: mean cosine to the 10 nearest individual COCO crops, plus the majority class among them;
  - size matching at ≥96 px for COCO and regional crops alike;
  - an anchor-relative score: class minus the same dataset's car/motorcycle/bicycle mean, which absorbs camera and blur domain shift.

  Running on Kaggle for RSUD20K (train) and BNVD (fewshot_pool). LVIS references are still not added.
- **Supervised upper bound** `src/train_supervised.py`: trains an Ultralytics detector (default YOLO11m) on the training images and scores dev with the same `load_shared` GT and `evaluate.py` as E1. It also saves Ultralytics' own per-class mAP as a cross-check.
  - Local check on fake data (32 copies of one car image): our car AP = 100 and Ultralytics' = 100.
  - A first check with only 4 images (1 training step per epoch) gave 0 because the model hadn't learned yet; logged so a 0 is never mistaken for a pipeline bug, or the reverse.
  - **Not run on real data yet:** the full run is likely over 2 GPU-hours and needs the user's OK once the E1 timing gives a per-model speed reference.
- `src/e1_prompts.py`: GT building factored into `load_shared()` (reused by the supervised script); local E1 checks re-run and pass.

## 2026-12-09 (Week 1, iteration 12): E1 timing, so E1 needs a scope decision
- **Timing run** ([results/e1-timing_20261209-0008_7d47e0f/](results/e1-timing_20261209-0008_7d47e0f/), ≤1.49 GPU-h): 50 RSUD20K **train** images, so no dev numbers were seen. Its AP values are meaningless (50 images, train split) and are not results.
- Per image per condition (13 classes, single mode): GDINO-T 7.7 s, GDINO-B 10.1 s, OWLv2 0.95 s, YOLO-World 2.15 s, YOLOE 1.1 s.
- **Full E1 on RSUD20K dev ≈ 80 GPU-h** (68 single + 12 full mode), 80% of it Grounding DINO single-class mode. Does not fit the ~30 GPU-h/week quota. Options in `docs/e1_budget.md`; **asked the user to choose.**
- Tried batching GDINO's per-class passes: scores identical (tested), but no speed-up locally (compute-bound). Batch size stays 1.

## 2026-12-09 (Week 1, iteration 13): appearance proxy v2, fp16 and supervised timing queued
- **Appearance proxy v2** ([results/appearance-v2_20261209-0041_218a668/](results/appearance-v2_20261209-0041_218a668/), ≤1.66 GPU-h):
  - Much more reliable than v1. Scores replicate across RSUD20K and BNVD for each encoder (DINOv2 ρ = 0.69, p = 0.013; CLIP ρ = 0.62, p = 0.031; n = 12 shared classes). DINOv2 and CLIP agree on BNVD (ρ = 0.73, p = 0.001) but not on RSUD20K (ρ = 0.21).
  - **Surprise, against the provisional 2×2:** Dhaka **bus** and **truck** are matched to COCO bus/truck in 80–94% of crops, so their appearance looks familiar to these encoders. The "familiar name / unfamiliar appearance" cell may shrink to rickshaw (and possibly covered van). Microbus crops look like cars (88–94%). The proxy fails for person (nearest is car).
  - Table and a proposed objective cell rule in `docs/class_taxonomy.md`. **Not frozen; user decision.**
- fp16 autocast added behind `--fp16` (off by default). Locally, top scores move by ≤0.005. **E0 fp32 vs fp16 on 500 COCO images queued** on Kaggle (GDINO-T, GDINO-B, OWLv2), with a 1-epoch YOLO11m timing run on RSUD20K for the supervised estimate.

## 2026-12-09 (Week 1, iteration 14): fp16 validated on E0
- [results/e0-fp16_20261209-0221_71f00a4/](results/e0-fp16_20261209-0221_71f00a4/) (≤0.49 GPU-h, Tesla T4). Same 500 COCO val images as E0, fp32 and fp16 in one run.
  - GDINO-T 51.38 → 51.40, GDINO-B 58.28 → 58.24, OWLv2 48.22 → 48.34 AP.
  - **All within the ±0.3 bar set in advance** (docs/e1_budget.md).
  - Model time per 500 images: GDINO-T 316 → 206 s (1.5×), GDINO-B 392 → 233 s (1.7×), OWLv2 231 → 71 s (3.2×).
- fp16 can therefore be used if the user approves option 2. It stays off by default until then.
- **Side observation:** this run's fp32 GDINO AP is higher than the original E0 (GDINO-T 50.92 → 51.38, GDINO-B 57.98 → 58.28); OWLv2 is unchanged (48.22). Likely cause: today's token-budget chunking puts more of COCO's 80 classes in each prompt (fewer chunks than the old fixed 20 per chunk). Vocabulary grouping therefore moves GDINO by ~0.3–0.5 AP, which matters for full-vocabulary comparisons. The GPU type may also differ from the first E0 run. Both stay close to the published numbers, so E0 still passes.

## 2026-12-09 (Week 1, iteration 15): supervised timing and evaluator cross-check on real data
- [results/sup-timing_20261209-0221_71f00a4/](results/sup-timing_20261209-0221_71f00a4/) (≤0.95 GPU-h): YOLO11m, **537 s per epoch** on RSUD20K train (18,681 images, T4).
- **Real-data cross-check of `evaluate.py`:** our per-class AP vs Ultralytics' own validation on the same 1-epoch model and dev images gives mean |Δ| 1.0 AP, max 3.5 (covered van, 40 boxes), in line with known protocol differences. The evaluator matches pycocotools exactly (synthetic test) and Ultralytics closely (real data). The 1-epoch AP values are not results.
- Budget table and proposal in `docs/e1_budget.md`: 50 epochs on de-duplicated RSUD20K + BNVD + Poribohon ≈ 8.6 GPU-h. **Needs the user's OK** (runs over 2 GPU-h).
- **De-duplicated RSUD20K train list** (`splits/rsud20k/train_dedup.txt`, from results/dedup-rsud20k_20261209-0320_2feb958, Kaggle CPU): 18,681 → 7,936 images, matching the audit's effective-unique estimate exactly.

## 2026-12-09 (Week 1, iteration 16): Poribohon-BD supervised upper bound launched
- Launched the only supervised run under the 2 GPU-h limit (estimated ≈1.3 h from the measured 537 s/epoch on 18.7k images): YOLO11m, 50 epochs, trained on `splits/poribohon/fewshot_pool.txt` (3,158 images) and scored on `splits/poribohon/dev.txt` with the shared evaluator. RSUD20K and BNVD runs still wait for the user's OK.

## 2026-12-09 (Week 1, iteration 17): user approvals; first supervised upper bound (Poribohon-BD dev)
- **User approved** the E1 cost cut (400-image dev subsets, fp16, GDINO single-class only for P0/P2/P5/C1) and the supervised runs (logged in decisions.md).
- **Poribohon-BD supervised upper bound** ([results/sup-poribohon_20261209-0450_fb396bb/](results/sup-poribohon_20261209-0450_fb396bb/), YOLO11m, 50 epochs, 3,158 train images, ≤1.75 GPU-h, training 1.57 h). Dev AP@[.5:.95] with 95% bootstrap CI:

  | class | n_gt | AP | 95% CI |
  |---|---|---|---|
  | easybike | 250 | 71.8 | 67.7–75.6 |
  | leguna | 126 | 69.3 | 61.1–76.1 |
  | CNG | 288 | 69.2 | 64.5–74.6 |
  | bus | 224 | 64.8 | 59.8–69.9 |
  | motorcycle | 310 | 63.4 | 58.8–68.8 |
  | rickshaw van | 291 | 62.8 | 59.0–66.7 |
  | car | 429 | 60.5 | 56.3–64.1 |
  | truck | 267 | 58.7 | 54.7–63.2 |
  | rickshaw | 467 | 46.9 | 42.4–52.1 |

  The local vehicles are not intrinsically hard to detect with supervision (easybike, leguna and CNG are the top three), so any large zero-shot gap on them will not be explained by the objects being hard to localise. Rickshaw is lowest (crowded, heavily occluded scenes are likely; not checked). Cross-check vs Ultralytics: ours is 0.5–3.2 lower (mean 1.9), consistently, as expected from 100 vs 300 detections/image. "rickshaw van" uses the still-undecided Poribohon "van" mapping.
- **push.py robustness fix:** a local DNS drop during polling contained the word "error" and was taken for a failed kernel, although the kernel completed fine. Polling now reads only Kaggle's status field and retries through network errors; downloads retry until the kernel log arrives (the first download broke off after 2 files).
- **Label pairs decided by the user** (all four pairs are the same vehicle; ShoppingVan = vendor cart, its own class). Label map, taxonomy and prompt draft updated; the P5 collision between rickshaw van and shopping van is gone.
- **E1 runner:** identical (class, prompt) pairs across conditions are run once in single mode and copied with `same_as` (e.g. P1 "car" = P0 "car"; C2 = the writers' P2 text for familiar classes).
- **Launched:** supervised RSUD20K (de-duplicated train) and BNVD (fewshot_pool), and the 400-image dev subsets (Kaggle CPU). Revised supervised estimate ≈11 GPU-h total, not 8.6: Poribohon ran at 113 s/epoch, not the 91 s scaled estimate.
- **P3 download approved by the user.** `src/p3_generate.py` now places Qwen2.5-VL-7B (~16.6 GB fp16) with accelerate (13 GiB per GPU, the rest in CPU RAM) and records the placement. Locally checked: the processor builds the text-only chat prompt correctly (134 tokens for CNG). Waiting for a free Kaggle GPU slot: both are busy with supervised training.

## 2026-12-09 (Week 1, iteration 18): dev subsets; BUG: BNVD fog images silently dropped
- **Dev subsets** ([results/dev-subsets_20261209-0822_93f92fb/](results/dev-subsets_20261209-0822_93f92fb/), Kaggle CPU): 400 images each; every class ≥50 instances, or all of them if dev has fewer (RSUD20K covered van 40, leguna 23).
- **BUG FOUND:** three scripts read split files with `.split()` (any whitespace) instead of by line. BNVD's fog images have spaces in their names ("Foggy Taton (101).jpg"), so **every foggy BNVD image was silently dropped**: 1,807 of 10,328 fewshot_pool images, 508 of 3,569 dev images. Found because the subset job reported 3,061 dev images instead of 3,569. RSUD20K and Poribohon have no spaces in file names and are unaffected. Fixed (`splitlines()`) in e1_prompts.py, train_supervised.py and appearance_sim.py.
- **Affected outputs, to be redone:**
  - BNVD dev subset: invalid (no fog images); rebuild.
  - Supervised BNVD run (still running): trains and evaluates without fog images; invalid, to be stopped and rerun.
  - Appearance v2 BNVD crops were sampled from the pool without fog images. The crops are still valid fewshot_pool images, but the sample under-represents fog. Rerun before the freeze. RSUD20K appearance is unaffected.
- The split files themselves (make_splits) were built from the loader directly and are correct (3,569 dev lines, 508 of them fog).
- BNVD supervised kernel **deleted at the user's choice** (the CLI has no cancel); ~1.2 GPU-h wasted, logged. The poller now treats a deleted kernel as finished instead of polling forever.
- **Frozen dev subsets** for RSUD20K and Poribohon copied to `splits/<dataset>/dev_subset.txt` (unaffected by the bug). BNVD subset rebuilding (CPU). P3 generation launched in the freed GPU slot. BNVD supervised reruns when a slot frees.

## 2026-12-09 (Week 1, iteration 19): P3 generation v0 (draft protocol): 11/18 valid
- **Ran** `src/p3_generate.py` exactly as `prompts/p3_protocol.md` specifies ([results/p3-generate_20261209-0931_b80748d/](results/p3-generate_20261209-0931_b80748d/); Qwen2.5-VL-7B-Instruct rev cc59489, 2 GPUs, ≤0.09 GPU-h).
- **Result:** 11 of 18 classes have a valid P3 (≤14 CLIP tokens, no name used): car, bus, pickup, microbus, covered van, rickshaw, rickshaw van, leguna, bhotbhoti, wheelbarrow, plus person skipped by design (so 10 vehicles). **No valid P3 after 4 attempts:** motorcycle, bicycle, truck, CNG, easybike, power tiller, shopping van.
- **Why:** 26 of 33 failed attempts were too long only. The instruction asks for ≤12 *words*, but 12 words is 15–22 CLIP tokens (commas and hyphens cost tokens), so the instruction and the check disagree. 3 attempts used a banned name (CNG → "auto rickshaw" twice, its own P1, which the instruction supplies as the category; motorcycle → "bike", "motorbike").
- **Quality (not checked by the protocol; reported, not edited):** several valid or near-valid outputs are factually wrong, e.g. bhotbhoti "two-wheeled", bus "yellow", bicycle "carries passengers" / "seatless scooter", colours like "typically red" applied to most classes. A text-only 7B model guesses colour and use. This is what P3 measures (the model's own knowledge), so the outputs stay as generated.
- **Not frozen; needs the user's decision** before the prompts freeze: (A) keep v0, with 7 classes reported as "no valid P3"; (B) revise the draft protocol so the instruction matches the check ("at most 8 words, no commas"), rerun once (~0.1 GPU-h) and report v0 too. B changes only the length wording, which is validity-driven, not tuning on quality. Logged as a proposal in decisions.md.
- BNVD supervised relaunched with the fix in the freed GPU slot.

## 2026-12-09 (Week 1, iteration 20): P3 v1 approved; Kaggle queueing
- **User approved** the P3 length fix; `prompts/p3_protocol.md` v1 says "at most 8 words, without commas" (version history added; v0 kept). Rerun pushed; it waits for a GPU slot.
- **Session restart killed the local pollers.** Kaggle jobs kept going. `kaggle/push.py --attach RUN_ID` now re-attaches to a pushed kernel and fetches its results; CLI calls time out after 15 min (one poller had printed a single status line in ~80 min, apparently hung).
- **Kaggle queueing:** sup-rsud20k has been QUEUED since 08:21 UTC (>85 min) and the relaunched sup-bnvd is QUEUED too; together they hold both GPU session slots, so P3 cannot start. Every kernel uses identical settings and P3 v0 ran fine meanwhile, so the cause is on Kaggle's side; the CLI gives no reason. Not yet verified: whether the weekly GPU quota is the cause (the CLI does not show quota).
- **Stuck RSUD20K kernel:** the API reported QUEUED since 08:21 UTC, but the user's Kaggle page did not list it, so it was a ghost likely holding a GPU slot. It never ran and had no outputs, so it was deleted and re-pushed (no GPU time used, none logged). P3 v1 and RSUD20K now compete for the freed slot; push.py retries every 5 min.
- **BNVD dev subset rebuilt and frozen** (`splits/bnvd/dev_subset.txt`, from [results/dev-subset-bnvd_20261209-0931_b80748d/](results/dev-subset-bnvd_20261209-0931_b80748d/)): all 3,569 dev images considered this time; 400 chosen, every class ≥50 instances, 40 fog images (10%, vs 14% of full dev). All three dev subsets are now frozen.

## 2026-12-09 (Week 1, iteration 21): RSUD20K supervised upper bound
- **Session restarted again**; pollers died, jobs continued on Kaggle. The queued P3 rerun had never been accepted (it was still retrying the push); re-pushed now that a slot is free. BNVD training running (re-attached).
- **RSUD20K supervised upper bound** ([results/sup-rsud20k_20261209-0949_96da998/](results/sup-rsud20k_20261209-0949_96da998/), YOLO11m, 50 epochs, de-duplicated train 7,936 images, evaluated on the official val = dev, training 3.52 GPU-h). Dev AP@[.5:.95], 95% bootstrap CI:

  | class | n_gt | AP | 95% CI |
  |---|---|---|---|
  | CNG | 590 | 79.3 | 77.2–81.4 |
  | rickshaw | 1587 | 75.4 | 73.8–76.8 |
  | car | 1420 | 73.7 | 72.1–75.2 |
  | motorcycle | 860 | 66.7 | 64.9–69.0 |
  | bus | 182 | 63.4 | 58.0–68.9 |
  | microbus | 241 | 63.3 | 57.6–68.8 |
  | person | 1917 | 62.8 | 61.2–64.4 |
  | pickup | 74 | 51.0 | 41.6–60.5 |
  | bicycle | 146 | 50.3 | 44.7–56.6 |
  | truck | 65 | 50.2 | 39.4–61.2 |
  | rickshaw van | 240 | 45.1 | 40.4–50.3 |
  | covered van | 40 | 42.5 | 28.1–56.7 |
  | leguna | 23 | 36.2 | 19.7–53.9 |

  As on Poribohon, CNG is the easiest class with supervision. Leguna is the opposite here (36.2, but only 23 dev instances, CI 20–54), and rickshaw is easy here (75.4) but the hardest on Poribohon (46.9): class difficulty depends on the dataset. The rare classes (leguna, covered van, truck, pickup) have very wide CIs; dev-level comparisons on them will be weak, as expected from the audit (RSUD20K leans on BNVD for low-n classes). Cross-check vs Ultralytics: mean |Δ| 2.0; largest leguna −8.2 (n=23).
- **GPU this week:** roughly 18–19 h logged so far (upper bounds) plus the running BNVD job (~4–5 h), so about 23 h of the ~30 h weekly quota by the time it finishes. The rest of this week's GPU should go to E1. Logged gpu_log rows for re-attached jobs now say "see meta.json" instead of a wrong wall time; the RSUD20K row was corrected by hand.
- **P3 v1 (approved wording)** ([results/p3-generate_20261209-1522_fd746d3/](results/p3-generate_20261209-1522_fd746d3/), ≤0.09 GPU-h): **15 of 17 vehicle classes valid** (v0: 10). Still none: bicycle (all 4 too long), shopping van (all 4 too long). The model often ignores "without commas"; the shorter word limit is what helped.
- **Issues for the freeze review (protocol-valid, so not edited):**
  - truck and pickup got the **identical** P3 "Large boxy four-wheeled cargo carrier". In full-vocabulary mode the detector cannot tell them apart by prompt; check_prompts flags duplicates within a condition. Options: accept and report, or use single-class mode only for these two in P3.
  - bhotbhoti's P3 says "auto rickshaw" (CNG's P1 name) and power tiller's says "car-like ... wheelbarrow attached" (other classes' names). The check bans only a class's own names, so these pass; they invite cross-class confusion, which E5 can measure.
  - Factual errors remain (motorcycle "metal body scooter", power tiller "car-like", bus "yellow"), as expected from a text-only model.

## 2026-12-09 (Week 1, iteration 22): Indian dataset for E4; second P2 kit
- Surveyed BMD-45, Indi2Go, IDD (+ DriveIndia); details and sources in docs/decisions.md. **BMD-45 recommended** (no login, CC BY 4.0, per-image download). BMD-45 annotations fetched (60 MB) and counted: 13 classes, no rickshaw/easybike/leguna, so E4 replicates the 2×2 on fewer classes (Three-wheeler as the unfamiliar-name local vehicle). Indi2Go fits the classes better but needs the user's Hugging Face login (hard stop 7).
- **P2 kit gap found:** the RSUD20K kit covers only 13 classes; easybike, bhotbhoti, power tiller, shopping van and wheelbarrow had no crops. `p2_kit.py` gained `--split-file` (writers see only fewshot_pool images, never dev/test) and `--classes`, plus name bans for those classes; a second kit is building on Kaggle CPU.
- Loop tick: BNVD appearance proxy re-launched with the split-file fix (same arguments as appearance-v2, BNVD only, est. ≤0.9 GPU-h), so the 2×2 appearance rule rests on the full fewshot_pool including fog. BNVD training and the second P2 kit still running. Waiting on the user: BMD-45 choice and the ~11 GB subset OK; P2 descriptions; freeze review.

## 2026-12-09 (Week 1, iteration 23): BMD-45 approved; subset splits frozen
- **User approved BMD-45** for E4 and a ~3,400-image subset (~11 GB est.), fetched on Kaggle only.
- **Leakage found and designed around:** BMD-45's train and val are randomly interleaved frames along one numbering (15,896 train/val switches between sorted neighbours; many neighbours 1–9 numbers apart), and the images come from fixed traffic cameras. Using its official split would put near-identical frames in our few-shot pool and test.
- **Splits** (`src/bmd45_subset.py`, `splits/bmd45/`): the number line is cut into 100 blocks of 10,000; blocks go to test/dev/pool (30/10/60%, seed 0); images within 300 numbers of a boundary between different parts are dropped (1,403). Test = val images in test blocks (BMD-45's test labels are withheld); dev and pool = train images in their blocks; each sub-sampled rarest class first. Sizes: test 1,500, dev 400, pool 1,500 images; every class ≥50 test instances (thinnest: Mini-bus 60). Self-check: no block shared between parts.
- **Loader** (`src/bmd45_fetch.py`): fetches only split-file images from the pinned HF revision 3e3f6a0; off Kaggle it refuses more than 20 images. `load_shared("bmd45", "train,val", split_file=...)` works unchanged for all runners; checked locally on 3 images (boxes drawn and verified by eye).
- **Draft label map** for bmd45 (marked ?, for the taxonomy review): Two-wheeler → motorcycle; Hatchback/Sedan/SUV/MUV → car; Bus, Truck, Bicycle → same; Three-wheeler → CNG? (same vehicle type: auto rickshaw); LCV → pickup?; Van → microbus?; Tempo-traveller and Mini-bus → own classes?.
- **Running:** fetch + DINOv2 near-duplicate audit between the parts (Kaggle CPU). If the block split still leaves pairs over cos 0.95, those test images get dropped before the freeze.
- **Second P2 kit built** ([results/p2-kit-bnvd_20261209-1551_dba4bba/](results/p2-kit-bnvd_20261209-1551_dba4bba/), Kaggle CPU): 12 crops each for Bhotbhoti, Easybike, PowerTiller, ShoppingVan, Wheelbarrow; all 60 verified to come from `splits/bnvd/fewshot_pool.txt` (3 from fog images). Contact-sheet check found 2 BNVD label errors (PowerTiller: a video subtitle overlay; ShoppingVan: a police vehicle), left out of the writers' zip `p2_kit/p2_kit_bnvd.zip` (gitignored, licensed images). Label-noise examples for the limitations section. Writer guide updated.

## 2026-12-09 (Week 1, iteration 24): BNVD supervised upper bound; all three upper bounds done
- **BNVD supervised upper bound** ([results/sup-bnvd_20261209-0937_6ddbb0f/](results/sup-bnvd_20261209-0937_6ddbb0f/), YOLO11m, 50 epochs, trained on fewshot_pool 10,328 images incl. fog, evaluated on full dev 3,569 images; training 4.49 GPU-h). Dev n_gt matches the full dev split (e.g. CNG 2,105), confirming the split-file fix. Dev AP@[.5:.95], 95% bootstrap CI:

  | class | n_gt | AP | 95% CI |
  |---|---|---|---|
  | power tiller | 282 | 77.8 | 75.3–80.4 |
  | leguna | 239 | 77.6 | 73.4–81.7 |
  | bus | 1217 | 77.1 | 75.4–78.6 |
  | bhotbhoti | 215 | 74.4 | 70.4–78.4 |
  | car | 2124 | 71.7 | 69.8–73.4 |
  | CNG | 2105 | 71.6 | 70.2–73.1 |
  | rickshaw | 2292 | 71.5 | 70.2–72.7 |
  | easybike | 819 | 70.3 | 68.4–72.4 |
  | bicycle | 620 | 64.6 | 62.0–67.1 |
  | wheelbarrow | 215 | 59.7 | 55.1–64.7 |
  | microbus | 637 | 55.0 | 51.8–58.7 |
  | truck | 703 | 54.0 | 50.5–57.9 |
  | rickshaw van | 534 | 52.3 | 49.4–55.6 |
  | pickup | 443 | 50.6 | 46.8–54.5 |
  | motorcycle | 1537 | 49.3 | 47.6–50.9 |
  | shopping van | 241 | 49.1 | 44.1–54.3 |
  | person | 2117 | 38.6 | 36.4–41.0 |

- **Across the three datasets:** the local vehicles (CNG, leguna, easybike, bhotbhoti, power tiller) sit in the upper half with supervision on BNVD and Poribohon; leguna's low RSUD20K score rests on 23 instances. So supervised detectors find these vehicles readily: a large zero-shot gap on them would not be explained by intrinsic difficulty. Motorcycle and person are low on BNVD (49, 39), likely small or crowded boxes; not checked. Cross-check vs Ultralytics: mean |Δ| 2.0 (largest pickup −6.3, microbus −5.8).
- **GPU this week:** 19.8 h logged (upper bounds, duplicate Poribohon row skipped), plus the BNVD appearance rerun now running (≤0.9 h). Remaining ≈9 h if the quota is 30 h (not verified on kaggle.com). BNVD GPU row corrected (the re-attached poller had logged 1.51 h).

## 2026-12-09 (Week 1, iteration 25): BMD-45 fetched and audited; splits frozen
- **Fetch + audit** ([results/bmd45-fetch_20261209-1616_0db0c30/](results/bmd45-fetch_20261209-1616_0db0c30/), Kaggle CPU, no GPU): 11.3 GB fetched on Kaggle (test 4.98, dev 1.33, pool 5.02 GB), as estimated; nothing came to the laptop.
- **Near-duplicates across parts (DINOv2 cos > 0.95):** test~pool 14 pairs (max 0.995), test~dev 2, dev~pool 3. Some pairs are far apart in the numbering (e.g. 155412 vs 329200 at 0.991): fixed cameras repeat near-identical empty scenes at different times, so block splitting alone cannot remove every duplicate. All 17 affected images (test or dev side) dropped without replacement (`splits/bmd45/near_dup_drop.txt`).
- **Frozen BMD-45 splits:** test 1,485, dev 398, pool 1,500; every class still ≥50 test instances (Mini-bus 60). For the paper: the leakage in BMD-45's official split is worth one sentence in the dataset section.

## 2026-12-09 (Week 1, iteration 26): India prompt draft; stuck kernel again
- **BNVD appearance kernel stuck**: QUEUED for 98 min although a GPU slot had been free since BNVD training finished; same pattern as the earlier RSUD20K ghost. It never ran, so it was deleted and re-pushed (no GPU time used).
- **India prompt draft** `prompts/v1_india_draft.json` (E4, not frozen): same conditions as the Bangladesh draft for the 10 shared classes BMD-45 maps to; P5 as Kannada (P5.kn) and Hindi (P5.hi) script, both needing a native-speaker check. Passes the 14-token check except two P5 WARNs (tempo traveller, expected for local script).
- **Design note for the paper:** "CNG" (Bangladesh) and "auto rickshaw" (India) name the same vehicle type, so E1 on both countries gives a within-object test of the naming gap. To be confirmed with the familiarity proxies, not assumed.
- `check_prompts.py` now expands prompts with the runner's own `expand()` (per-language dicts), so the checker and the runner read prompt files identically; the Bangladesh draft gives the same output as before.
- **Open for the user:** P2 for India: reuse the Bangladesh writers' descriptions for shared classes, or a third kit from BMD-45's fewshot_pool (same protocol, more writing).
- Loop tick (2026-12-10): BNVD appearance rerun queued again (31 min at check; watching). Caption-frequency proxy re-launched on Kaggle CPU with every Latin-script P0/P1/P6/C1 string from both prompt drafts (77 terms, 44 new, incl. all India names). Already known from the first run: "auto rickshaw" 76 vs "cng" 3 in CC3M (3.3M captions), both far below "truck" 8,018.
- **Name frequency incl. India** ([results/name-freq_20261209-1812_e50a708/](results/name-freq_20261209-1812_e50a708/), Kaggle CPU): reproduces the first run's 36 counts exactly. India: "two-wheeler" 0, "three-wheeler" 0, "tempo traveller" 0 in CC3M, so BMD-45's own labels are as unfamiliar to caption corpora as "leguna"; "auto rickshaw" 76, "lorry" 282, "hatchback" 95. Details and three 2×2 proposals in docs/class_taxonomy.md (for the freeze review). Notably, motorcycle under its Indian name "two-wheeler" is a familiar object with an unfamiliar name: a naturally occurring version of the C1 control.
- **Name-familiarity proxy 3 (provisional, P3 descriptions)** `src/name_desc_sim.py` → [results/name-desc-sim_p3v1/name_desc_sim.csv](results/name-desc-sim_p3v1/name_desc_sim.csv) (local CPU). Cosine between P0 (name) and the P3 description, and P1 (category) vs P3, in each detector's text encoder, for the 15 classes with a valid P3.
  - OWLv2 CLIP: lowest name–description cosine for bhotbhoti 0.34 and leguna 0.35, while their categories score 0.78 and 0.80, consistent with a lexical gap. **But CNG scores 0.67** (near car, 0.68) despite 3 caption occurrences: "cng" is a single CLIP token, so the caption and embedding proxies disagree for it. Pickup is low (0.37) because its P3 text is the generic one shared with truck: this proxy inherits description quality.
  - Grounding DINO BERT (mean-pooled): compressed range 0.23–0.54 with car and truck among the lowest; mean-pooled BERT similarity is known to be poorly calibrated. **Uninformative as computed**; consider dropping it or using GDINO's projected text features.
  - To be recomputed with P2 (human) descriptions; not a finding yet.
- **BNVD appearance rerun queued 77 min again** with no other GPU job running. Second time in a row, so the weekly GPU quota may be exhausted (hard stop 6); asked the user to check kaggle.com instead of re-pushing again.
- Loop tick 19:49 UTC: the BNVD appearance rerun left Kaggle's queue and is RUNNING after ~2 h queued, so the delay was Kaggle capacity, not an exhausted quota. Nothing else unblocked: E1 waits on P2 and the freeze.
- **BNVD appearance rerun with fog** ([results/appearance-bnvd_20261209-1738_94370af/](results/appearance-bnvd_20261209-1738_94370af/), 0.37 GPU-h runtime after ~1.9 h queued): most classes within ±0.05 of the fog-less run, but **truck's own-class kNN share drops 0.89 → 0.74, just under the proposed 75% familiar-appearance cut**. CNG rises 0.57 → 0.68. The threshold rule needs a decision for borderline classes before the freeze (options and a recommendation in docs/class_taxonomy.md). GPU row corrected to runtime.
- Loop tick: `appearance_sim.py` gained BMD-45 support (HF loader; BMD-45's car/two-wheeler/bicycle names added as anchors, no effect on the Bangladesh datasets). Launched on BMD-45's fewshot_pool (Kaggle GPU, est. ≤0.5 h runtime) so the India 2×2 has a measured appearance proxy before the freeze.
- **BMD-45 appearance proxy** ([results/appearance-bmd45_20261209-2055_068d70f/](results/appearance-bmd45_20261209-2055_068d70f/), 0.12 GPU-h): car types, two-wheeler, bus and bicycle look familiar (own COCO class 0.83–0.98); three-wheeler (0.42, nearest car), LCV (0.51), tempo-traveller (0.63) and mini-bus (0.71) do not. **Truck is 0.735, just under the 75% cut, as on BNVD (0.74)**: the borderline-class decision now affects both countries. India now has all three familiarity proxies except the description-based one (no India descriptions yet).
- Loop tick: **BMD-45 supervised upper bound** launched (YOLO11m, 50 epochs, trained on the 1,500-image fewshot_pool, scored on the 398-image dev; est. ~0.8 GPU-h by scaling Poribohon's 1.57 h for 3,158 images). `train_supervised.py` now handles BMD-45: images fetched from HF, YOLO labels written beside them (Ultralytics looks there because the folders are images_000/…). Local smoke test on 3 images: labels round-trip exactly, Ultralytics found all 31 boxes, pipeline ran end to end (numbers meaningless). GPU this week ≈20.7 h logged before this run.

## 2026-12-10 (Week 1, iteration 27): BMD-45 supervised upper bound; all four upper bounds done
- **BMD-45 supervised** ([results/sup-bmd45_20261209-2206_8a88dbd/](results/sup-bmd45_20261209-2206_8a88dbd/), YOLO11m, 50 epochs, 1,500 pool images, 398 dev images; training 0.72 GPU-h). Dev AP@[.5:.95] in shared classes, 95% bootstrap CI:

  | class (BMD-45 label) | n_gt | AP | 95% CI |
  |---|---|---|---|
  | CNG (Three-wheeler) | 670 | 78.0 | 74.9–80.5 |
  | car (4 car types merged) | 880 | 73.8 | 71.1–76.6 |
  | motorcycle (Two-wheeler) | 1889 | 64.9 | 62.7–67.0 |
  | bus | 144 | 57.6 | 50.1–64.7 |
  | bicycle | 50 | 56.7 | 46.0–65.7 |
  | pickup (LCV) | 189 | 55.7 | 49.1–62.5 |
  | tempo traveller | 53 | 53.2 | 40.1–65.8 |
  | truck | 104 | 45.8 | 37.5–55.0 |
  | minibus (Mini-bus) | 50 | 38.1 | 24.6–52.3 |
  | microbus (Van) | 50 | 31.4 | 19.0–46.5 |

- **Consistent across all four datasets:** the auto-rickshaw-type vehicle (CNG / Three-wheeler) is the easiest or near-easiest class with supervision (79.3 RSUD20K, 69.2 Poribohon, 71.6 BNVD, 78.0 BMD-45). Any large zero-shot gap on it cannot be put down to intrinsic detection difficulty.
- Cross-check vs Ultralytics (raw 13 classes): matching classes are 1–6 points lower in our scorer as before (Three-wheeler 78.0 vs 78.8), tempo-traveller −9.8 (n=53). "car" is not comparable: we merge four car types that Ultralytics scores separately (32–55), and merging removes their mutual confusions.
- Small dev classes (bicycle, minibus, microbus, tempo traveller: 50–53 instances) have wide CIs; final comparisons rest on the 1,485-image test split.
- GPU this week ≈21.5 h logged (upper bounds).
- **User decision: borderline group for the appearance axis.** New `src/appearance_cells.py` applies it to the existing kNN results ([results/appearance-cells_e1d5a7d/](results/appearance-cells_e1d5a7d/)): car, motorcycle, bicycle and bus are familiar in both countries; truck is borderline in both; everything else is unfamiliar. Two freeze points flagged: microbus (car-like, but no COCO counterpart) and India's minibus (0.708 if counted as a bus).
- **User decision: microbus counts as car** on the appearance axis → familiar in both countries (0.935 / 0.871). Rerun: [results/appearance-cells_e862da9/](results/appearance-cells_e862da9/). Still open: India's minibus counterpart.
- **Course reports drafted** at the user's request: `docs/course/proposal.html/.pdf` (Milestone 1, 2 pages) and `docs/course/midreport.html/.pdf` (Milestone 2, 3 pages), rendered with headless Chrome. Every number is from the result files cited above. Placeholders the user must fill in (highlighted): repository link, instructor's proposal feedback, and the plan for the second P2 writer. **The user says they are the only group member**, so the protocol's two independent P2 writers (and the planned three-writer kits) need a new plan; not changed here, pending the user's decision.
- **User decision:** P2 = the user's set + one outside volunteer's independent set (docs/decisions.md). Mid-report updated and re-rendered.

## 2026-12-23: P2 writer packages
- Fixed the P2 guide (the example primed the CNG answer; it still said three writers) and built two ready-to-send writer zips. No experiments ran. E1 still waits on P2 and the freeze review, and the course final is due the last class in December. Details in docs/decisions.md.
- User confirmed the P2 writers: the user + one outside volunteer. The user's prior exposure to the CNG example is logged as a limitation.
- Built `p2_site/`, a private Next.js site for writing the P2 descriptions (tested locally on desktop and phone sizes; not deployed; the user hosts it on Vercel).
- `p2_site/`: a Send button now saves finished sets to a private Vercel Blob store (user request); every submission is kept. Tested against a stand-in storage service, not yet on Vercel.
- **P2 site deployed** at the user's request: Vercel project `p2-descriptions` (https://p2-descriptions.vercel.app, private key needed) with a private Blob store. Checked live: no key gives 401 for the page, images and submit; all pictures load with the key; one test submission was stored, read back and deleted. The key is only in the gitignored `p2_site/.env.site-key`. Delete the project and store after collection.

## 2026-12-24 (Week 3): P2 written by two AI models; E1/E2 code ready; waiting for the freeze
- **User decision:** two AI models write P2 instead of people, to save time (docs/decisions.md 2026-12-24). `opus` and `sonnet` each described 18 anonymised contact sheets; both sets pass the checker after `opus` shortened two of its own texts. P2 must be reported as model-written. Mid-report, README and guide corrected; mid-report PDF re-rendered (3 pages).
- **`prompts/v1_draft.json` is now complete** for Bangladesh (P0–P6, C1; C2 = P2). No valid P3 for bicycle and shopping van.
- **Bug found before the run:** OWLv2 crashed on any text over 16 tokens, which would have killed every OWLv2 P5 run. Fixed by truncating; affected cells are flagged in the E2 tables.
- **New code:** P7 runner, two-GPU launcher (`src/run_e1.py`), E2 decomposition (`src/e2_decompose.py`) with a bootstrap that matches the original scorer exactly on random data (`tests/test_e2.py`).
- **Running:** Kaggle smoke tests on 4 images per dataset (RSUD20K, BNVD), results pending; their numbers are not results.
- **Novelty check done:** no high overlap; LV-OSD (2605.28271) added as partial.
- **Behind schedule:** the plan put E1 in week 2 and E2 in week 3. Neither has run. Kaggle quota: 30 h unused, resets 2026-12-26 00:00 UTC.
- **Next:** user approves the freeze (2×2 grid, prompts v1, Bangla spellings) and the E1 GPU time (about 20 session-hours for all three Bangladesh datasets, extrapolated from the 2026-12-09 timing and two GPUs per session, not yet confirmed), then E1 → E2 → figure → demo polish.

## 2026-12-25: Bangladesh FROZEN, E1 launched
- User approved the freeze and the GPU time ("Freeze and run"); details in docs/decisions.md. All 22 smoke-test jobs passed (4 images each; not results).
- **Running on Kaggle:** E1 on RSUD20K and BNVD dev subsets, then Poribohon. About 15 GPU-h estimated from the smoke timings.
- E2 figure script written and tested on made-up numbers only; the scatter's labels overlap and need fixing on the real data.
- **Next:** E2 tables and figures when the runs land, then the demo and README.
- Resumed at 02:17 local after the app closed: both E1 runs still running on Kaggle, pollers re-attached, Poribohon queued behind RSUD20K. Quota: 23.61 of 30 GPU-h left. Scatter figure fixed: every point sits at its true caption count, only labels are moved (checked on made-up numbers).

### E1 + E2 on RSUD20K (dev subset): first real results
- **Done:** all 11 E1 jobs, 5.86 GPU-h, [results/e1-rsud20k_20261224-1802_0f0bee0/](results/e1-rsud20k_20261224-1802_0f0bee0/) (raw predictions stay local). E2 with 1,000 paired resamples: [results/e2-rsud20k_385c151/](results/e2-rsud20k_385c151/) (`ap.csv`, `decomposition.csv`, `summary.json`). Figures: `figures/lexical_share_*`, `figures/ap_gap_*`. The supervised detector is scored on the same images. Person is excluded from group numbers.
- **Name-free prompts help rare names a little and hurt common names** (class × model cells; single-class / full-vocabulary):

| Group | Median lexical gain | Gain CI above 0 | Gain CI below 0 | Median gain, P2 only | Median lexical share |
|---|---|---|---|---|---|
| Unfamiliar name (5 classes, 25 cells) | +5.01 / +7.26 | 15 / 22 | 2 / 2 | +0.69 / +0.40 | 0.11 / 0.12 |
| Familiar name (7 classes, 35 cells) | −9.16 / −7.48 | 2 / 6 | 23 / 19 | −16.33 / −12.58 | −0.36 / −0.19 |

- **H1 is at best partly supported here.** The direction is as predicted, but the recovered share is small (median 11–12% of the gap), not "a large share". The gain uses the best of up to five name-free prompts, which biases it upward; the unbiased P2-only gain is near zero. Largest single-class shares: covered van 0.64 [0.44, 0.87] (YOLOE) and 0.59 [0.42, 0.83] (OWLv2), microbus 0.56 [0.40, 0.71] (OWLv2 exemplars; negative or not significant for the other four models).
- **Leguna stays poor under every prompt:** best name-free AP 7.30 (OWLv2, 5 exemplars) against 37.54 supervised.
- **Exploratory, not pre-registered:** the English category name (P1) often beats every description. OWLv2 single: CNG 18.74 → 40.6, microbus 20.57 → 45.2, covered van 2.9 → 31.3. P1 is not name-free, so the frozen lexical gain does not count it and may understate the naming problem. Needs a decision on how to report it.
- **H3, first half holds:** Bangla-script median AP is 1.08 or lower for every model and mode. Grounding DINO reaches 11.01 on CNG, probably by detecting salient objects whatever the text says.
- **C1 control:** with the nonce word, car AP falls to 0.26 or lower for OWLv2, YOLO-World and YOLOE, but Grounding DINO Base keeps 37.38 of 51.82 (Tiny 21.32 of 54.76). Grounding DINO's single-class scores therefore partly measure objectness, not word understanding.
- **Caveats:** one dataset, dev only, CIs not corrected for multiple comparisons; `gain_p` of 0.0 means < 0.002.
- **Correction:** the 06:25 chat update gave OWLv2's best leguna AP as 10.8; that was one exemplar seed. The three-seed mean is 7.30.
- **Next:** the same for BNVD and Poribohon (both running).

### E1 + E2 on BNVD (dev subset, 400 images)
- **Done:** 11 jobs, 6.45 GPU-h, [results/e1-bnvd_20261224-1802_0f0bee0/](results/e1-bnvd_20261224-1802_0f0bee0/); E2 in [results/e2-bnvd_4ccf59f/](results/e2-bnvd_4ccf59f/). Figures now show both datasets.

| Group (single-class / full-vocabulary) | Median lexical gain | Gain CI above 0 | Gain CI below 0 | Median gain, P2 only | Median lexical share |
|---|---|---|---|---|---|
| Unfamiliar name (8 classes, 40 cells) | +2.34 / +4.13 | 23 / 31 | 3 / 1 | +1.34 / +1.31 | 0.04 / 0.06 |
| Familiar name (8 classes, 40 cells) | −3.95 / −5.08 | 7 / 5 | 22 / 21 | −9.45 / −8.44 | −0.11 / −0.11 |

- **The direction replicates, the size is smaller still.** Rare names gain, common names lose, but the median recovered share is only 4–6% of the gap. H1's "large share" is not supported on either dataset.
- **Two RSUD20K readings do not hold here:**
  - *Leguna:* on RSUD20K nothing helped; on BNVD OWLv2 with one exemplar goes from 0.29 to 35.49 (three-seed mean; share 0.47), while the other four models gain nothing significant in single-class mode. So leguna is not simply an "appearance" failure; it depends on dataset and prompt type.
  - *P1 for CNG:* "auto rickshaw" does **not** help OWLv2 on BNVD (24.96 → 17.93; RSUD20K 18.74 → 40.61). P1 does replicate for microbus ("minivan", 13.84 → 32.41). P1 is not a general fix. The exploratory median P1 − P0 for rare names is +5.98 / +2.92 (RSUD20K +3.79 / +4.89).
- **Exemplars are the strongest name-free prompt for OWLv2** in several rare classes (leguna, easybike, rickshaw van, shopping van), but only OWLv2 was run with exemplars, so this is one model.
- **H3 first half and C1 replicate:** Bangla-script medians are 0.42 or lower (highest single cells: Grounding DINO Base 13.16 in full mode, YOLO-World 9.82 in single mode). Nonce word for car: 0.02 or lower for OWLv2, YOLO-World and YOLOE; Grounding DINO Base keeps 6.16 of 22.93 (single) and 32.49 of 41.33 (full).
- **Caveats:** as for RSUD20K. Several classes have only 50–55 instances. BNVD's supervised detector reaches 74.54 on leguna against 37.54 on RSUD20K, so lexical shares are not directly comparable across datasets.

### E1 + E2 on Poribohon-BD (dev subset, 400 images), and all three Bangladesh datasets together
- **Done:** 11 jobs, 2.91 GPU-h, [results/e1-poribohon_20261225-0004_385c151/](results/e1-poribohon_20261225-0004_385c151/); E2 in [results/e2-poribohon_044b702/](results/e2-poribohon_044b702/). E1 total: 15.22 GPU-h (approved: about 20). All group numbers below are in each run's `summary.json`.
- **Fix:** where zero-shot already matches the supervised detector there is no gap to divide by, so the share is undefined (7 Poribohon cells, all motorcycle). Those cells are now left out of the median share and counted; figures skip a class unless at least 3 of 5 detectors have a share. RSUD20K and BNVD numbers did not change.

| Dataset (single-class / full-vocabulary) | Rare names: median gain | CI above 0 | CI below 0 | P2-only gain | Median share | Common names: median gain | CI above 0 | CI below 0 |
|---|---|---|---|---|---|---|---|---|
| RSUD20K | +5.01 / +7.26 | 15 / 22 of 25 | 2 / 2 | +0.69 / +0.40 | 0.11 / 0.12 | −9.16 / −7.48 | 2 / 6 of 35 | 23 / 19 |
| BNVD | +2.34 / +4.13 | 23 / 31 of 40 | 3 / 1 | +1.34 / +1.31 | 0.04 / 0.06 | −3.95 / −5.08 | 7 / 5 of 40 | 22 / 21 |
| Poribohon | +7.71 / +9.92 | 12 / 17 of 20 | 4 / 3 | +2.41 / +2.58 | 0.11 / 0.15 | −3.87 / −6.33 | 2 / 1 of 25 | 16 / 16 |

- **H1 (dev, Bangladesh): direction supported, size not.** Without the name, rare-name classes gain and common-name classes lose, in all three datasets. But the median recovered share is 4–15%, not "a large share". Most of the gap remains under every prompt.
- **Exploratory: exemplars, not words, are the best lever for OWLv2.** OWLv2 median AP on rare-name classes, single-class mode, P0 → P2 → five exemplars: RSUD20K 2.90 → 2.53 → 24.03; BNVD 0.95 → 4.19 → 15.34; Poribohon 3.31 → 8.25 → 18.31. Five exemplars beat the name in 15 of 17 rare-name classes (single) and 16 of 17 (full), but in only 7 of 20 common-name classes in each mode. An exemplar also carries appearance information, so this gain is not purely lexical. One model only.
- **H3 first half holds:** Bangla-script median AP is 2.55 or lower for every model, mode and dataset (highest single cell 14.26, YOLO-World on Poribohon).
- **C1 holds:** nonce word for car gives AP 0.44 or lower for OWLv2, YOLO-World and YOLOE in all datasets. Grounding DINO keeps a large part of its score in most cases.
- **Threats:** dev only; intervals not corrected for multiple comparisons; "best of five" inflates the lexical gain; every rare-name class except microbus also looks unfamiliar, so name and appearance are confounded in this data and only C1 separates them; P2 written by AI models.
- **For the user (protocol section 10):** the planned headline (large lexical recovery) is not supported. The best-supported story is "mostly not the word; example images help more than words". That makes exemplars for a second model (YOLOE visual prompts) and E2D the key next experiments. H2 (few-shot) and H4 (India) are untested.
- **Next:** course final report.
- **Course final report drafted:** `docs/course/finalreport.html/.pdf` (4 pages), numbers from the E2 `summary.json`, `ap.csv` files and the entries above. It discloses AI help with code, experiments and drafting. The user still has to review it.

## 2026-12-26: P7 with YOLOE (all three Bangladesh dev subsets)
- **Done:** [results/p7-yoloe_20261225-0756_eaf2371/](results/p7-yoloe_20261225-0756_eaf2371/), 1.98 GPU-h (approved: 2-3), all 6 jobs ok. New E2 folders including YOLOE exemplars: `results/e2-{rsud20k,bnvd,poribohon}-p7y_eaf2371/`. Compared with the first E2 tables only YOLOE rows changed and no gain fell. `figures/` now show the new tables; the first tables stay in place.
- **Group results with YOLOE exemplars** (single-class / full-vocabulary):

| Dataset | Rare names: median gain | CI above 0 | CI below 0 | Median share | Common names: median gain | CI above 0 | CI below 0 |
|---|---|---|---|---|---|---|---|
| RSUD20K | +6.34 / +8.45 | 17 / 22 of 25 | 1 / 2 | 0.12 / 0.14 | −6.74 / −7.48 | 2 / 7 of 35 | 22 / 19 |
| BNVD | +4.66 / +7.53 | 25 / 33 of 40 | 3 / 1 | 0.08 / 0.12 | −3.27 / −4.76 | 7 / 6 of 40 | 18 / 20 |
| Poribohon | +7.76 / +10.55 | 12 / 17 of 20 | 4 / 3 | 0.11 / 0.15 | −3.68 / −6.33 | 2 / 1 of 25 | 15 / 16 |

- **The pooled share hides two groups of detectors.** Median share on rare names over the datasets and modes: OWLv2 0.14 to 0.37 and YOLOE 0.26 to 0.37 (exemplars available), against −0.03 to 0.15 for Grounding DINO and YOLO-World (text only). H1 as written allows exemplars, so its verdict depends on the detector: still well under half of the gap, but not "a few percent" for the exemplar models.
- **Exemplars replicate on a second detector (exploratory).** Rare names, five exemplars against the local name: YOLOE 16 of 17 classes single, 17 of 17 full; OWLv2 15 and 16 of 17. Common names: YOLOE 5 of 20 single, 6 of 20 full; OWLv2 7 and 7 of 20.
- **CORRECTION: "example images beat words" was too strong.** Earlier entries and the report draft compared exemplars with the local name and the descriptions only. Against the English name (P1), five exemplars win in 13 of 17 rare classes for YOLOE (both modes) but only 10 (single) and 9 (full) of 17 for OWLv2. On RSUD20K, OWLv2's median is higher with P1 (31.32) than with exemplars (24.03).
- **P1 closes little of the gap too (exploratory):** median share on rare names 0.10 / 0.07, 0.10 / 0.04, 0.15 / 0.05 (RSUD20K, BNVD, Poribohon; Grounding DINO has no single-class P1).
- **Caveats:** win counts compare point estimates (mean of 3 seeds), not significance tests; dev only; exemplars also carry appearance; the two detectors take exemplars in different forms (crop / whole image plus box).
- **For E2D:** the baseline to beat is the better of P1 and the exemplars, not P0.
- `src/e2_summary.py` now reports both exemplar detectors, the P1 comparison and the share per detector. Course report corrected (abstract, 4.1, 4.2, 5, 8).
- **Next:** user reviews the report. Open: India (E4), few-shot (E3), E2D (E6). Weekly novelty check due 2026-12-28.

## 2026-12-26 (later): demo checked for the course presentation
- **Ran:** the demo on one wide street photo (BMD-45 `250973.png`, 1920x1080), through its API with all five detectors, and once through the browser page with OWLv2. All ran without errors.
- **Problem found:** the P7 panel used a fixed score threshold (0.97), but each exemplar's scores sit in a different range. One crop gave 20 boxes and another gave none.
- **Fix:** the slider now shows the best N matches (default 3). With nine single exemplars on this photo, the top match was a labelled three-wheeler (IoU >= 0.6) for seven. This is a demo check on one photo, not a result.
- **Not affected:** E1/E2 numbers, which use AP over all scores and no threshold.
- **Not tested:** CPU-only run, Colab.

## 2026-12-26 (later): two problems with the supervised upper bound (raised by the user, confirmed)
- **Weights were not kept.** `src/train_supervised.py` deleted them after scoring dev, so no upper-bound model can be scored on test. Retraining all four takes about 10.3 GPU-h (`train_seconds` in the four `meta.json`: RSUD20K 3.52, BNVD 4.49, Poribohon 1.57, BMD-45 0.72), plus setup and scoring. **Needs the user's OK.** The script now keeps `best.pt` and `last.pt` (gitignored); this change is compiled but not yet run.
- **Checkpoint chosen on dev.** Ultralytics picks `best.pt` on the dev images we then score, so AP_sup is optimistic. Best minus last epoch, overall dev mAP50-95 (`train/results.csv`): RSUD20K 1.64, BNVD 0.28, Poribohon 0, BMD-45 0. This is an estimate of the size, not an exact bias, and single classes may differ more.
- **Effect on E2:** subtracting these amounts from every class's AP_sup moves the median lexical share per detector, rare names, by at most 1.4 points (RSUD20K OWLv2 full 0.368 to 0.381). The H1 reading does not change. E2 files are left as they are.
- **Open decision:** which checkpoint the final test numbers use. Proposal: `last.pt`, fixed before the test split is unlocked, because no dev image influences the choice.

## 2026-12-26 (later): correction to the demo check (spotted by the user)
- **Wrong above:** "the top match was a labelled three-wheeler for seven" of nine exemplars. In BMD-45 `250973.png` only the small yellow auto rickshaw is labelled Three-wheeler. The large orange box vehicle is labelled **LCV** (light commercial vehicle).
- **Correct count** (IoU >= 0.6): the top match was the LCV for six exemplars, the labelled Three-wheeler for one, and neither for two.
- **So on this photo** every prompt also marks vehicles of other classes. The switch to best-N in the demo still stands (a fixed cutoff gave 0 to 20 boxes), but this photo is not evidence that P7 finds auto rickshaws.
- E1/E2 numbers are not affected: they are scored against dataset labels, and this photo is not part of them.

## 2026-12-26 (later): setup instructions tested in a clean environment
- **Gap fixed:** `clip` (Ultralytics fork, needed by YOLO-World and YOLOE) was missing from `requirements.txt`; now pinned to the installed commit. README setup rewritten, with a check step.
- **Tested:** fresh Python 3.13 environment on Windows, CPU-only torch, installed from `requirements.txt`; `pip check` clean; `test_evaluate.py` and `test_e2.py` pass; the demo function runs on CPU with OWLv2 (58 s) and YOLOE (14 s), with the same box counts as on the GPU.
- **Not tested:** downloading the weights from scratch (they were already cached), Linux, macOS, Colab.
