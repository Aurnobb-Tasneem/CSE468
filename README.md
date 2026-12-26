# Is it the word or the object?
### Decomposing open-vocabulary detector failures on South Asian vehicles (CSE 468, NSU)

Open-vocabulary detectors (Grounding DINO, OWLv2, YOLO-World, YOLOE) do badly on Bangladeshi and Indian vehicles such as CNGs, legunas, easybikes and cycle rickshaws. This project asks **why**:
- Does the model **not know the word** ("CNG", "leguna")? This is a lexical gap.
- Or has it **never seen the object**? This is a visual gap.

We compare prompts that use the name, a name-free visual description and an image exemplar. Few-shot training and the Indian data are planned but not done yet. The full protocol is in [CLAUDE.md](CLAUDE.md); progress is in [RESEARCH_LOG.md](RESEARCH_LOG.md).

## Demo (course checkpoint)
Upload a traffic photo, pick a vehicle (this fills in the prompts used in the experiments; you can edit them), and compare side by side what a detector finds when prompted with:
- **P0:** the vehicle's local name, such as "CNG";
- **P1:** a common English name, such as "auto rickshaw";
- **P2:** a name-free description;
- **P7:** a tight crop of one example vehicle (OWLv2 image-guided detection).

### Setup
You need Python 3.13 and [git](https://git-scm.com/). Run these from the project folder (Windows PowerShell):
```
python -m venv .venv-ml
.venv-ml\Scripts\pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv-ml\Scripts\pip install -r requirements.txt
.venv-ml\Scripts\python demo\app.py            # then open http://127.0.0.1:7860
```
- **Speed on CPU:** about 15 seconds (YOLOE) to 1 minute (OWLv2 with an example image) per click on our laptop.
- **NVIDIA GPU (faster):** in the second command use `torch==2.14.1+cu130 torchvision==0.29.1+cu130` and `https://download.pytorch.org/whl/cu130`.
- **Linux / macOS (not tested):** use `.venv-ml/bin/` instead of `.venv-ml\Scripts\`, and `/` in paths.
- **Colab (not tested):** run `pip install -r requirements.txt`, then `python demo/app.py --share` for a public link.
- The first run downloads model weights (about 1–2 GB, plus about 0.6 GB the first time you use YOLOE) from Hugging Face and Ultralytics.

Tips:
- Crop the exemplar **tightly** around one vehicle. Another object inside the crop can become the query instead.
- P7 shows the best N matches (default 3) instead of using a score threshold, because each exemplar's scores sit in a different range. It always draws N boxes, even if the vehicle is not in the photo.

### Check that it works
```
.venv-ml\Scripts\python tests\test_evaluate.py    # AP scoring; no model needed
.venv-ml\Scripts\python tests\test_e2.py          # gap calculation; no model needed
```
Each finishes without an error if the setup is correct.

## Running experiments
Heavy runs go to Kaggle GPUs via `kaggle/push.py`. It bundles `src/` with the commit hash, attaches datasets, waits for a free GPU slot, downloads results into `results/<run_id>/`, and logs GPU time in `docs/gpu_log.md`. Each script's docstring says how to run it.

| Path | What |
|---|---|
| `src/models.py` | One interface for all detectors (text prompts; OWLv2 and YOLOE exemplar prompts) |
| `src/e0_coco.py` | E0 sanity check on COCO (passed, see `docs/e0_reference.md`) |
| `src/yolo_data.py`, `src/audit.py` | Dataset loading (RSUD20K, BNVD, Poribohon-BD) and the data audit |
| `src/tokenizer_check.py`, `src/name_freq.py`, `src/appearance_sim.py` | Familiarity proxies |
| `src/run_e1.py`, `src/e1_prompts.py`, `src/e1_exemplars.py` | E1: every prompt condition on one dataset |
| `src/e2_decompose.py`, `src/e2_summary.py`, `src/plots/e2_figures.py` | E2: lexical gain, visual gap, confidence intervals, figures |
| `src/p2_kit.py` | Crops and checker for the P2 descriptions (written by two AI models from training crops) |
| `docs/` | Taxonomy, decisions, related work, venues, GPU log |

## Data and licenses
We do not redistribute data. Datasets are attached on Kaggle from their original uploads: RSUD20K (CC BY-NC 4.0), BNVD (license unconfirmed), Poribohon-BD (CC BY 4.0).

## AI assistance
Code, experiment runs and the research log were produced with Claude Code (Anthropic) under the student's direction. `RESEARCH_LOG.md` records what was done. The name-free P2 descriptions were written by two AI models (Claude Opus and Claude Sonnet) from anonymised training crops, not by people.
