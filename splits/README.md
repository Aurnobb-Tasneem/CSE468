# Frozen splits

One folder per dataset: `fewshot_pool.txt`, `dev.txt`, `test.txt` (image paths relative to the dataset root on Kaggle) and `split_stats.csv`. **Never edit a frozen split.** Changes go in a new versioned folder, with the reason in `docs/decisions.md`. `test` is locked until week 6 (CLAUDE.md §4).

| Dataset | Frozen | Source run | Method |
|---|---|---|---|
| poribohon | 2026-12-09 | results/splits-poribohon_20261208-2307_fd2d06b (commit fd2d06b) | group-aware 60/20/20, seed 0, bicycle dropped |
| bnvd | 2026-12-09 | results/splits-bnvd_20261208-2307_fd2d06b (commit fd2d06b) | group-aware 60/20/20, seed 0, no classes dropped |
| rsud20k | 2026-12-09 | official splits | official train = fewshot_pool, val = dev, test = test |

`rsud20k/train_dedup.txt`: one image per near-duplicate group of RSUD20K train (7,936 of 18,681; representative = most boxes, ties by name). From results/dedup-rsud20k_20261209-0320_2feb958 (commit 2feb958). Used for few-shot sampling and, if approved, supervised training.

`<dataset>/dev_subset.txt`: frozen 400-image dev subsets for E1/E2 development (user-approved 2026-12-09; rarest class first to ≥50 instances, then random fill, seed 0). rsud20k and poribohon from results/dev-subsets_20261209-0822_93f92fb (commit 93f92fb). The bnvd subset from that run is INVALID (fog images dropped by the split-file reading bug) and is rebuilt separately.
bnvd/dev_subset.txt: rebuilt with the split-file fix from results/dev-subset-bnvd_20261209-0931_b80748d (commit b80748d); all 3,569 dev images considered, 40 of the 400 chosen are fog images.

`bmd45/` (E4, India): frozen 2026-12-09 by `src/bmd45_subset.py` (block-based split of BMD-45's interleaved frame numbering; see RESEARCH_LOG iteration 23) minus 17 cross-part near-duplicates from the DINOv2 audit in results/bmd45-fetch_20261209-1616_0db0c30 (`near_dup_drop.txt`). test 1,485 (from BMD-45 val), dev 398, fewshot_pool 1,500 (from BMD-45 train); every class ≥50 test instances. Images are fetched from iisc-aim/BMD-45 at revision 3e3f6a0 by `src/bmd45_fetch.py`.
