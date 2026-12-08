# Decisions

Dated record of protocol decisions, dataset choices and any change to frozen items (with reason).

## 2026-12-09: Using teammates' Kaggle GPU quota
Kaggle quota is per account, and Kaggle's terms do not allow sharing account credentials. So teammates' API tokens are **not** copied into this repo or onto this machine. Instead, a teammate runs the same `kaggle/push.py` from their own machine with their own credentials (or Claude Code running on their machine does), and the outputs are committed to this repo. Each run's account is logged in `docs/gpu_log.md`.
