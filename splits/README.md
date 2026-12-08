# Frozen splits

One folder per dataset: `fewshot_pool.txt`, `dev.txt`, `test.txt` (image paths relative to the dataset root on Kaggle) and `split_stats.csv`. **Never edit a frozen split.** Changes go in a new versioned folder, with the reason in `docs/decisions.md`. `test` is locked until week 6 (CLAUDE.md §4).

| Dataset | Frozen | Source run | Method |
|---|---|---|---|
| poribohon | 2026-12-09 | results/splits-poribohon_20261208-2307_fd2d06b (commit fd2d06b) | group-aware 60/20/20, seed 0, bicycle dropped |
| bnvd | 2026-12-09 | results/splits-bnvd_20261208-2307_fd2d06b (commit fd2d06b) | group-aware 60/20/20, seed 0, no classes dropped |
| rsud20k | 2026-12-09 | official splits | official train = fewshot_pool, val = dev, test = test |
