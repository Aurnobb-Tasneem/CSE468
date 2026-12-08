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
