# Research Project: "Is it the word or the object?"
## Decomposing open-vocabulary detector failures on regional (South Asian) vehicles

You are my research engineer for an 8-week project (Dec 9, 2026 to early Feb 2027). I am a student in CSE 553 Computer Vision at North South University, Dhaka, in a 3-person group. **The primary target is a Q1 journal** (see Section 10 for what that requires). A CVPR/ICCV/WACV workshop paper is the fallback. I will write the paper after week 8, so your job is to produce **rigorous, reproducible experiments, clean result tables and figures, and an honest research log** that the paper can be written from.

Read this whole file before doing anything. Re-read it at the start of every session.

---

## 1. Research question

Open-vocabulary detectors (Grounding DINO, OWLv2, YOLO-World, YOLOE) perform very badly on South Asian vehicles when prompted with class names:
- BMD-45 (Bengaluru): Grounding DINO zero-shot scores about 0.13 mAP.
- Indi2Go (India): OWLv2 and Grounding DINO score about 11–14 AP.
- RSUD20K (Bangladesh): Grounding DINO scores about 9 mAP.

Nobody has asked **why**. We separate two failure causes:

- **Lexical (naming) gap:** the model can see the object but does not understand the word ("CNG", "leguna", "easybike").
- **Visual (appearance) gap:** the model has never learned what the object looks like, whatever you call it (a Dhaka bus looks nothing like a Western bus).

### Hypotheses
- **H1:** For classes with unfamiliar names, a name-free visual description or an image exemplar recovers a large share of the gap to a supervised detector. For classes with familiar names but unfamiliar appearance, it does not.
- **H2:** Naming failures close with very few labeled examples (k ≤ 5). Appearance failures need many more (k ≥ 30).
- **H3:** Local-language (Bangla-script) prompts perform near chance on detectors whose text encoder cannot tokenize Bangla. Romanized local names perform somewhere between Bangla script and English descriptions.
- **H4:** The pattern holds in two countries (Bangladesh and India), so it is a property of the models, not of one dataset.

### The 2×2 design (core of the paper)
Assign every class to a cell **before** seeing any results, and write the assignment and its justification to `docs/class_taxonomy.md`:

|                    | Familiar appearance        | Unfamiliar appearance                |
|--------------------|----------------------------|--------------------------------------|
| **Familiar name**   | car, motorcycle, bicycle   | bus (Dhaka style), truck (local), rickshaw |
| **Unfamiliar name** | *control: familiar objects renamed with nonce words* | CNG, leguna, easybike, van (pedal), human hauler |

Name familiarity must be measured, not guessed. Use proxies such as:
- word frequency of the class name in a public caption corpus (e.g., a CC3M or COCO-captions subset available on Hugging Face);
- the text-encoder tokenization (how many sub-tokens, whether it falls back to unknown tokens);
- the cosine similarity between the name embedding and a description embedding.

Appearance familiarity: use the similarity of class crops to the nearest COCO or LVIS class in DINOv2 or CLIP image-embedding space.

Exact class lists depend on the datasets. Adjust the table after you inspect them, but **freeze it before running prompt experiments** and log the freeze date.

---

## 2. Prior work we must position against (cite; do not claim their results as ours)

- **Kaul et al., "Multi-Modal Classifiers for Open-Vocabulary Object Detection" (ICML 2023)**, https://arxiv.org/abs/2306.05493 . This shows LLM descriptions plus image exemplars help rare LVIS classes. **This is our closest prior work.** Our difference: we *decompose* failures into lexical vs. visual with a controlled design on real regional objects, add local-language prompts, and measure few-shot curves per failure type.
- **Parashar et al., "The Neglected Tails in Vision-Language Models" (CVPR 2024)**, https://arxiv.org/abs/2401.12425 . Frequent synonyms help zero-shot *classification*. They did not test detection.
- **Udandarao et al., "No 'Zero-Shot' Without Exponential Data"**, https://arxiv.org/abs/2404.04125 .
- **"Do Open-Vocabulary Detectors Transfer to Aerial Imagery?" (2026)**, https://arxiv.org/abs/2601.22164 . This is our template for evaluation protocol. Key lesson: vocabulary size changes results a lot, so we report both single-class and full-vocabulary prompting.
- **BMD-45** (https://arxiv.org/abs/2604.24419), **Indi2Go** (https://arxiv.org/abs/2611.35802), **DhakaSense** (https://arxiv.org/abs/2611.35184), **RSUD20K** (https://arxiv.org/abs/2401.07322). These are regional datasets with name-only zero-shot baselines.
- **"Does Your VFM Speak Plant?"** (https://arxiv.org/abs/2604.09920) and **"Few-Shot Adaptation of Grounding DINO for Agriculture"** (https://arxiv.org/abs/2504.07252). These are prompt-sensitivity and few-shot work in another domain.
- **To check:** ViTPrompt (CVPR 2026, training-free prompt refinement with visual tokens) and the LearnOpenCV blog post "YOLOE on Indian roads". Read both and record any overlap in `docs/related_work.md`.

**Novelty watch:** every Monday, search arXiv and Google Scholar for new papers on open-vocabulary detection with regional, South Asian or cultural objects, or with prompt decomposition. Log the findings in `docs/related_work.md` with date, link, one-paragraph summary and overlap risk (none/partial/high). If you find high overlap, **stop and tell me** before continuing.

---

## 3. Compute and environment

- Code runs locally for development, and on **Kaggle GPU notebooks** for heavy runs, driven by the Kaggle CLI (`kaggle kernels push / status / output`).
- **Credentials:** my `kaggle.json` is in `~/.kaggle/`. Never print it, copy it, commit it, or paste it into notebooks. Add `kaggle.json`, `.env` and `*.token` to `.gitignore` on day one. If anything asks for a password, token or Hugging Face login, stop and ask me.
- Kernel metadata must set `"enable_gpu": true` and `"enable_internet": true`. Attach datasets via `dataset_sources` where possible.
- **GPU budget:** Kaggle gives roughly 30 GPU-hours per week (verify the current quota). Before any run expected to take more than 2 GPU-hours, tell me the estimate and wait for my OK. Track usage in `docs/gpu_log.md`.
- Pin all package versions in `requirements.txt`. Record the exact model checkpoint IDs and versions used for every result.
- Use git from day one with small commits. Every result file must record the commit hash that produced it.

### Repository layout
```
configs/          one YAML per experiment (dataset, model, prompt set, k, seed)
data/             gitignored; scripts/ download and convert data
docs/             class_taxonomy.md, related_work.md, decisions.md, gpu_log.md
prompts/          prompt sets as versioned JSON (never edit after freeze; add v2 instead)
src/              loaders, model wrappers, eval, few-shot training
kaggle/           kernel templates + push/poll scripts
results/          raw predictions (json) + metrics (csv), one folder per run id
figures/          generated by scripts in src/plots, never by hand
RESEARCH_LOG.md   dated entries: what ran, what came out, what it means, next step
```

---

## 4. Data

Use the primary data from Bangladesh plus at least one Indian dataset for H4.

Candidates (verify availability, license and annotation format for each, and log it in `docs/decisions.md`):
- **Bangladesh:** DhakaAI (Dataset Ninja / Kaggle), Poribohon-BD (Mendeley), RSUD20K (GitHub), BNVD.
- **India:** BMD-45, IDD, Indi2Go (use whichever is downloadable and licensed for research).

Steps:
1. Convert everything to COCO JSON format.
2. Harmonize class names across datasets into one shared taxonomy, documented in `docs/class_taxonomy.md`.
3. Audit each dataset for duplicate or near-duplicate images (DINOv2 embeddings, cosine > 0.95), label errors and class counts. Report the numbers.
4. Create **frozen splits** with a fixed seed:
   - `fewshot_pool` (for selecting k-shot examples);
   - `dev` (for prompt development and choosing thresholds);
   - `test` (**locked**, used only in week 6 and later for final numbers).
   Store split files in git.
5. Drop or merge classes with fewer than ~50 test instances, and log why.

**Rule:** do not look at `test` metrics while designing prompts or hyperparameters. All tuning happens on `dev`.

---

## 5. Models

Use these zero-shot detectors (use official Hugging Face / Ultralytics weights; verify the IDs):
- Grounding DINO Tiny and Base (`transformers`, IDEA-Research checkpoints);
- OWLv2 (`google/owlv2-base-patch16-ensemble`, which supports both text and image-guided queries);
- YOLO-World v2 (Ultralytics);
- YOLOE (Ultralytics, which supports text and visual prompts);
- optional, if time allows: one recent detector-VLM (e.g., LLMDet or Florence-2) for breadth.

Upper bound: a supervised detector (YOLO11 or RT-DETR) fine-tuned on the full training data, giving the "gap to close" for each class.

Before running experiments, inspect each text encoder's tokenizer on our class names and Bangla strings. Grounding DINO uses a BERT English tokenizer and will likely map Bangla script to unknown tokens. Record this per model; it matters for H3.

---

## 6. Experiments

### E0: Sanity checks (week 1)
Run each model on 50 COCO images with standard classes, and confirm the numbers are near published values. If not, the wrapper is broken; fix it before anything else.

### E1: Prompt conditions (zero-shot, all models)
Store each class's prompts in `prompts/v1.json`, then freeze it:

| ID | Condition | Example (CNG) |
|----|-----------|---------------|
| P0 | Local name (English script) | "CNG" |
| P1 | Generic English category | "auto rickshaw" |
| P2 | Human-written visual description, **no name** | "small green three-wheeled vehicle with a metal cage cabin" |
| P3 | LLM-written description, fixed protocol (same instruction for every class, logged) | (generated) |
| P4 | Name + description | "CNG, a small green three-wheeled ..." |
| P5 | Bangla script name | "সিএনজি" |
| P6 | Romanized / alternative local names | "CNG auto", "baby taxi" |
| P7 | Image exemplar (OWLv2 image-guided, YOLOE visual prompt), using 1 and 5 exemplars from `fewshot_pool` | crops |
| C1 | **Control:** familiar classes renamed to nonce words ("blicket") | car → "blicket" |
| C2 | **Control:** familiar classes with descriptions only | "four-wheeled passenger car" |

Two of the group members (not me alone) write the P2 descriptions independently from looking at training images. Average the two, or report both, to reduce author bias.

Two vocabulary modes:
- **single-class:** prompt one class at a time; computes per-class AP, removes confusion between classes.
- **full-vocabulary:** all classes in one prompt; realistic deployment setting.

Report both.

### E2: Decomposition metrics (per class, per model)
- **Lexical gain** = AP(best name-free prompt: P2/P3/P7) − AP(P0).
- **Residual visual gap** = AP(supervised upper bound) − AP(best zero-shot prompt).
- **Lexical share** = lexical gain / (AP_supervised − AP(P0)).

Plot lexical share against measured name familiarity and appearance familiarity. That scatter plot is the main figure of the paper.

### E3: Few-shot curves
- k ∈ {0, 1, 5, 10, 30} labeled images per class, sampled from `fewshot_pool`, 3 seeds each.
- Methods, using the cheapest adaptation each model supports:
  - YOLO-World / YOLOE prompt tuning or linear probing;
  - OWLv2 image-conditioned queries with k exemplars (no training);
  - one fine-tuned baseline: Grounding DINO fine-tuning via MM-Grounding-DINO or an established open-source script, only if it fits the GPU budget.
- Plot AP vs. k separately for each 2×2 cell. H2 predicts different curve shapes.

### E4: Cross-country replication (H4)
Repeat E1–E2 (and E3 if budget allows) on the Indian dataset with the same protocol.

### E5: Error analysis
For each model on dev:
- confusion between similar classes (CNG vs. leguna vs. easybike, rickshaw vs. van);
- the "head-noun cross-fire" DhakaSense mentions (e.g., "cycle rickshaw" vs. "auto rickshaw");
- false positives on background objects;
- one page of qualitative examples per failure type, saved to `figures/qualitative/`.

### E6: Method contribution, "Exemplar-to-Description" (E2D) (required for the Q1 track)
An analysis-only paper is weaker for a Q1 journal. Add one simple, training-free method that follows from the decomposition:

1. Given k exemplar crops of a class (k = 1–5), a VLM writes a **name-free visual description**. Use an open, free VLM such as Qwen2.5-VL-7B or InternVL; no paid APIs.
2. That description becomes the detector's text prompt. Optionally fuse it with the image-exemplar query (OWLv2 / YOLOE).
3. **Routing:** use the measured name-familiarity score to decide per class whether to prompt with the name, the generated description, or both.

Compare E2D against all of the following, at the same k, on both countries:
- P0 (name);
- P2/P3 (human/LLM descriptions);
- P7 (exemplar only);
- few-shot fine-tuning from E3.

The method must be justified by the E2 results. If E2 shows little lexical gap, report that honestly and frame E2D as a negative result.

### Statistics
- Bootstrap 95% confidence intervals over test images (1,000 resamples) for every headline number.
- Paired comparisons between prompt conditions on the same images.
- Report mean ± std over seeds for few-shot.
- Never report a single-seed few-shot result as a finding.

---

## 7. Week-by-week plan

| Week | Dates | Goals | Exit criteria |
|------|-------|-------|---------------|
| 1 | Dec 9–15 | Repo, Kaggle pipeline, data download and audit, E0 | E0 matches published numbers; data audit table in log |
| 2 | Dec 16–22 | Freeze taxonomy and prompts; E1 on dev for Bangladesh | Dev results table for all models × prompts |
| **Course checkpoint** | late Dec (check Canvas date) | Gradio demo + README + course report from E1 dev results | Demo runs on a laptop CPU/Colab with clear instructions |
| 3 | Dec 23–29 | Supervised upper bound; E2 metrics; familiarity proxies | Decomposition scatter plot (dev) |
| 4 | Dec 30–Jan 5 | E3 few-shot, Bangladesh | AP-vs-k curves with seeds |
| 5 | Jan 6–12 | E4 India replication | Same tables for India |
| 6 | Jan 13–19 | E6 E2D method on dev (both countries); then **unlock test split** and run all final numbers once | E2D dev results; final tables with CIs from one script |
| 7 | Jan 20–26 | E5 error analysis, ablations (E2D components, k, VLM choice), robustness checks | Qualitative figures; ablation table |
| 8 | Jan 27–Feb 2 | Freeze everything; package benchmark release; write `docs/paper_kit.md` | Paper kit and release complete |

If a week slips, protect in this order: E1 > E2 > E4 > E6 > E3 > E5. E4 and E6 rank high because a Q1 journal needs two countries and a method. Tell me early if a week is slipping; don't silently cut scope.

### The course checkpoint (graded, comes first)
The course needs runnable code, a README and a 5-minute demo by the last class in December.

Build `demo/app.py` (Gradio): upload a traffic image, pick a model and a prompt condition, and show boxes side by side for P0 vs. P2 vs. P7. It must run on CPU (slowly is fine) or Colab.

---

## 8. Final deliverable at week 8: `docs/paper_kit.md`

It contains:
- the final research question and the verdict on each hypothesis (supported / partly / not supported, with the numbers);
- every table as CSV and Markdown, every figure as PDF/PNG, each with the script and commit that made it;
- a methods description precise enough to reproduce (datasets, splits, prompts, models, versions, hyperparameters, seeds, GPU hours);
- limitations and threats to validity (dataset label noise, author bias in descriptions, prompt sensitivity, small classes);
- a related-work comparison table: us vs. Kaul 2023, Neglected Tails, the aerial OVD paper, BMD-45, Indi2Go;
- a suggested paper outline and the 3 strongest claims the evidence supports, plus the claims it does **not** support.

---

## 9. Rules for you (Claude Code)

1. **Never invent or estimate numbers.** Every number in the log, tables or paper kit must come from a result file produced by code in this repo. If a run failed, say so.
2. **Pre-registration:** the class taxonomy, prompt set v1, splits and metrics are frozen before running on them. Later changes go in new versions (v2) with the reason logged in `docs/decisions.md`. Report the v1 results anyway.
3. **No test-set peeking** before week 6.
4. Report surprising, negative or contradicting results prominently. They are findings, not failures.
5. Update `RESEARCH_LOG.md` at the end of every session with:
   - what ran;
   - results, with links to result files;
   - interpretation;
   - open questions;
   - next steps.
6. Ask me before:
   - any run over 2 GPU-hours;
   - adding a dataset or model not listed here;
   - changing frozen protocol items;
   - deleting results.
7. Keep code simple and readable; my teammates and I must be able to explain every part in our demo and viva. Add a short docstring for what each script does and how to run it.
8. At the start of each session, summarize where we are in the plan (week, last result, next step) in 5 lines or fewer.
9. I am responsible for the final paper and must disclose AI assistance according to my course and venue policy. Keep the log detailed enough that I can describe exactly what you did.

---

## 10. Q1 journal track: what it requires

Q1 reviewers expect more than a course project or a workshop paper. Build toward these from week 1, not at the end:

1. **Scale and breadth**
   - At least 2 countries (E4 is mandatory, not optional).
   - At least 4 detectors from different families.
   - Every class with enough test instances for confidence intervals.
2. **A method, not only an analysis.** Deliver the E2D method (E6) with ablations.
3. **Rigor**
   - Frozen protocol (Rule 2).
   - Bootstrap CIs.
   - Multiple seeds.
   - Paired significance tests.
   - Inter-annotator check on the human-written descriptions: two writers, measure how much their prompts' AP differs.
4. **A reusable contribution.** Release the following as a public benchmark with a clear license, respecting each source dataset's license; don't re-host data whose license forbids it, ship conversion scripts instead:
   - harmonized taxonomy;
   - frozen splits;
   - prompt sets (all conditions);
   - evaluation scripts.
5. **Generality.** In the discussion, connect the finding to other regions' vehicles (tuk-tuks, jeepneys, matatus). If a small public dataset of any of these exists and time allows, add it as a third-region sanity check, but ask me first.
6. **Venue fit.** Compile a shortlist of 4–5 candidate journals into `docs/venues.md`. Candidates to check include IEEE T-ITS, Pattern Recognition, Engineering Applications of AI, Expert Systems with Applications, Image and Vision Computing and Neurocomputing. For each, give:
   - its **current** SJR/JCR quartile (verify on scimagojr.com; don't assume);
   - scope fit;
   - typical length;
   - review time;
   - APC/open-access costs;
   - whether they accept a preprint on arXiv.
   Also note 2–3 workshop fallbacks with 2027 deadlines.
7. **Novelty defense.** In `docs/paper_kit.md`, write a one-page "Why this is not Kaul et al. 2023 on new data" argument backed by our own results.

Be honest about this in the log: if by week 5 the results look too weak for a Q1 journal (e.g., no clear lexical/visual separation), tell me directly and suggest the best realistic venue instead.

---

## First session: start here
1. Read this file and confirm the plan in 5 lines or fewer.
2. Check: Python version, GPU availability locally, that the `kaggle` CLI works (`kaggle kernels list --mine`), and git status.
3. Set up the repo layout, `.gitignore`, `requirements.txt` and `RESEARCH_LOG.md`.
4. Find and verify the Bangladesh datasets (availability, license, format, class list). Report back before downloading anything over 5 GB.
5. Propose the draft 2×2 class assignment from the real class lists, for my review.
