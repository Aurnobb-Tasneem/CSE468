# Is it the word or the object?
### Decomposing open-vocabulary detector failures on South Asian vehicles (CSE 553, NSU)

Open-vocabulary detectors (Grounding DINO, OWLv2, YOLO-World, YOLOE) do badly on Bangladeshi and Indian vehicles such as CNGs, legunas, easybikes and cycle rickshaws. This project asks **why**:
- Does the model **not know the word** ("CNG", "leguna")? This is a lexical gap.
- Or has it **never seen the object**? This is a visual gap.

We compare prompts that use the name, a name-free visual description, and an image exemplar, plus few-shot adaptation. The full protocol is in [CLAUDE.md](CLAUDE.md); progress is in [RESEARCH_LOG.md](RESEARCH_LOG.md).

## Demo (course checkpoint)
Upload a traffic photo and compare, side by side, what a detector finds when prompted with:
- **P0:** the vehicle's name;
- **P2:** a name-free description you type;
- **P7:** a tight crop of one example vehicle (OWLv2 image-guided detection).

```
python -m venv .venv-ml
.venv-ml\Scripts\pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.venv-ml\Scripts\pip install -r requirements.txt
.venv-ml\Scripts\python demo\app.py            # then open http://127.0.0.1:7860
```
- **No NVIDIA GPU:** install torch from `https://download.pytorch.org/whl/cpu` instead. The demo runs on CPU, just slower (a few seconds per model).
- **Colab:** run the same three install commands, then start the demo with `python demo/app.py --share` for a public link.
- The first run downloads model weights (about 1–2 GB) from Hugging Face and Ultralytics.

Tips:
- Crop the exemplar **tightly** around one vehicle. Another object inside the crop can become the query instead.
- Exemplar scores bunch near 1, so the P7 threshold slider starts at 0.97.

## Running experiments
Heavy runs go to Kaggle GPUs via `kaggle/push.py`. It bundles `src/` with the commit hash, attaches datasets, waits for a free GPU slot, downloads results into `results/<run_id>/`, and logs GPU time in `docs/gpu_log.md`. Each script's docstring says how to run it.

| Path | What |
|---|---|
| `src/models.py` | One interface for all detectors (text prompts; OWLv2 exemplar prompts) |
| `src/e0_coco.py` | E0 sanity check on COCO (passed, see `docs/e0_reference.md`) |
| `src/yolo_data.py`, `src/audit.py` | Dataset loading (RSUD20K, BNVD, Poribohon-BD) and the data audit |
| `src/tokenizer_check.py`, `src/name_freq.py`, `src/appearance_sim.py` | Familiarity proxies |
| `src/p2_kit.py` | Crops and checker for the P2 descriptions (written by two AI models from training crops) |
| `docs/` | Taxonomy, decisions, related work, venues, GPU log |

## Data and licenses
We do not redistribute data. Datasets are attached on Kaggle from their original uploads: RSUD20K (CC BY-NC 4.0), BNVD (license unconfirmed), Poribohon-BD (CC BY 4.0).

## AI assistance
Code, experiment runs and the research log were produced with Claude Code (Anthropic) under the group's direction. `RESEARCH_LOG.md` records what was done. The name-free P2 descriptions were written by two AI models (Claude Opus and Claude Sonnet) from anonymised training crops, not by people.
