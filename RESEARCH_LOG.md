# Research log

Dated entries: what ran, results (with links to result files), interpretation, open questions, next steps.

## 2026-12-09 (Week 1, day 1)

**What ran**
- Environment check. Local machine: Python 3.13.14, NVIDIA GTX 1650 Ti (4 GB; development only, heavy runs go to Kaggle), git 2.49, Kaggle CLI 2.2.5. `kaggle kernels list --mine` works; credentials are in `~/.kaggle/access_token` (new token format), so there's no `kaggle.json`. Kaggle account: aurnobb.
- Created the repo layout from CLAUDE.md §3, `.gitignore` (credentials, data, weights) and `requirements.txt` (pinned to the latest PyPI versions on 2026-12-09).

**Results:** none yet.

**Open questions**
- Kaggle weekly GPU quota: still to be checked (it isn't exposed in the CLI; check kaggle.com/me/account).
- Teammates' GPU quota: how to use it without sharing credentials (see `docs/decisions.md`).

**Next steps:** verify the Bangladesh datasets, then draft the 2×2 assignment.
