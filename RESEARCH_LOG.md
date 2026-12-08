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
