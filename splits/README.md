# Frozen splits

One folder per dataset: `fewshot_pool.txt`, `dev.txt`, `test.txt` (image paths relative to the dataset root on Kaggle) and `split_stats.csv`. **Never edit a frozen split.** Changes go in a new versioned folder, with the reason in `docs/decisions.md`. `test` is locked until week 6 (CLAUDE.md §4).

| Dataset | Frozen | Source run | Method |
|---|---|---|---|
| poribohon | 2026-12-09 | results/splits-poribohon_20261208-2307_fd2d06b (commit fd2d06b) | group-aware 60/20/20, seed 0, bicycle dropped |
| bnvd | 2026-12-09 | results/splits-bnvd_20261208-2307_fd2d06b (commit fd2d06b) | group-aware 60/20/20, seed 0, no classes dropped |
| rsud20k | 2026-12-09 | official splits | official train = fewshot_pool, val = dev, test = test |

`rsud20k/train_dedup.txt`: one image per near-duplicate group of RSUD20K train (7,936 of 18,681; representative = most boxes, ties by name). From results/dedup-rsud20k_20261209-0320_2feb958 (commit 2feb958). Used for few-shot sampling and, if approved, supervised training.
