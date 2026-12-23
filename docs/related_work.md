# Related work and novelty watch

Each entry: date checked, link, one-paragraph summary, overlap risk (none / partial / high).

## 2026-12-09: first novelty check
Method: Claude Code literature-search subagent (web search, arXiv and CVF pages; mostly abstracts and HTML, not full PDFs). Verify each claim against the paper before citing it.

**High-overlap papers: none found.**

### Corrections to facts stated in CLAUDE.md (must not reach the paper as written)
- **RSUD20K (2401.07322):** the "~9 mAP for Grounding DINO" is **not** zero-shot detection AP. It is the mAP of YOLOv6 trained on Grounding DINO pseudo-labels (9.0 / 8.8 / 9.3 for S/M/L, vs 66.3 with human labels). The pseudo-labels used prompts of class name plus a ChatGPT description (15–20 words), so **RSUD20K already used LLM descriptions**, close to our P3/P4. We must say so and position against it.
- **DhakaSense (2611.35184):** runs **no** zero-shot OVD. The "head-noun cross-fire" is a one-sentence remark justifying its labeling pipeline, not a tested result. It merges easybikes into cycle rickshaws. E5 should cite it as a motivation, not as evidence.
- **Indi2Go (2611.35802):** the real title is "A 360 Vision Dataset for Two-Wheeler-Centric Autonomous Driving in Mixed Traffic". Name-prompted 29-class AP: OWLv2 14.41, GDINO-B 11.15, GDINO-T 4.47. On the 7 classes shared with COCO: 29.53 / 29.88 / 13.74. No failure analysis.
- **BMD-45 (2604.24419):** GDINO zero-shot "0.13" mAP@0.50:0.95 on 3,000 Bengaluru images; the prompt isn't described, and it's unclear whether 0.13 is a fraction or a percent. Its 14 classes are generic (3-Wheeler and Tempo Traveller are the only regional ones), so it fits our 2×2 poorly.
- All seven arXiv IDs in CLAUDE.md resolve to the papers named.

### Named checks
| Paper | Link | Summary | Overlap |
|---|---|---|---|
| ViTPrompt (CVPR 2026, Qin et al.) | openaccess.thecvf.com/content/CVPR2026/html/Qin_ViTPrompt_Training-Free_Prompt_Refinement_with_Visual_Tokens_for_Open-Vocabulary_Detection_CVPR_2026_paper.html | Test-time: high-confidence first-pass detections supply visual tokens that are added to the text prompt; a second pass refines boxes and scores. Training-free, OOD robustness. | **partial (low):** near our P7/E2D fusion, but no lexical/visual analysis, no regional data, no descriptions. Possible extra E6 baseline. |
| LearnOpenCV "YOLOE on Indian roads" | not found | Two searches found no such post. | unknown: **need the URL from the user** |

### Other relevant papers found
| Date | Paper | Link | Summary | Overlap |
|---|---|---|---|---|
| 2026-11-23 | LexiDet-OVD (WACV 2027) | arxiv.org/abs/2611.29851 | Lexical sensitivity of GDINO-T, OWL-ViT, OWLv2 and YOLO-World-v2 to synonyms, templates, paraphrases, attributes and hypernyms on 30-class COCO/LVIS subsets. English only. | **partial:** same detectors, lexical angle; robustness, not decomposition; no nonce words, regional data or Bangla. Cite. |
| 2025-05-27 | Roboflow100-VL (NeurIPS 2025 D&B) | arxiv.org/abs/2505.20612 | GPT-4o writes per-class instructions from names + few-shot images (hand-edited); reports GPT-4o "often overlooks the few-shot images"; descriptions go to MLLMs only. | **partial:** nearest exemplar→description pipeline. Lesson for E2D: enforce name-free output and verify the VLM uses the image. |
| 2025-06-30 | Visual Textualization for Image Prompted OD (ICCV 2025) | arxiv.org/abs/2506.23785 | Projects exemplars into text-feature space as tokens for Grounding DINO (a learned module, apparently). | **partial:** same goal as E2D, but in embedding space, not language. Baseline or point of contrast. |
| 2024-10-20 | Few-shot OD Considering Text Describability | arxiv.org/abs/2410.15315 | Measures "text describability" by CLIP zero-shot accuracy; for low-describability classes OVD has no few-shot advantage. | **partial:** close to H2 and a familiarity proxy. Must cite, and set our two-axis (name × appearance) design apart from its single axis. |
| 2026-04-02 | VLMs Need Words (COLM 2026) | arxiv.org/abs/2604.02486 | VLMs do better on nameable entities; arbitrary names help. Not detection. | partial (conceptual): motivates the lexical gap and C1. |
| 2026-07-06 | Failing to See or Failing to Know? (EACL 2027 Findings) | arxiv.org/abs/2607.04683 | Attributes VQA errors to perception vs knowledge and routes fixes. | none–partial: same decompose-and-route logic, different task. |
| 2026-01-13 | Do OVDs Transfer to Aerial Imagery? | arxiv.org/abs/2601.22164 | Vocabulary shrinkage about 15× improvement; synonyms and domain prefixes don't help; semantic confusion dominates. | protocol template; partly supports the lexical hypothesis. |
| 2026 | PuMVR (orthographic bias, Punjabi scripts) | arxiv.org/abs/2606.20770 | Script effects in multilingual VLMs; reasoning tasks. | none: supporting citation for H3. |
| 2025-07-26 | DriveIndia (ITSC 2025) | arxiv.org/abs/2507.19912 | 66,986 images, 24 classes, YOLO baselines. | none: candidate India dataset for E4; license unstated. |

**Implication for the paper:** LexiDet-OVD, Roboflow100-VL, Text Describability and ViTPrompt each touch one piece of our project. None decomposes failures into naming vs appearance with a controlled design on real regional objects. The novelty defense (CLAUDE.md §10.7) needs to address all four, plus RSUD20K's own use of LLM descriptions.

## 2026-12-24: weekly check (covers the missed 14 and 21 December checks)
Method: three web searches by Claude Code (search summaries only; no papers read in full). **No high overlap found.**
- New: **LV-OSD** (arxiv.org/abs/2605.28271): detection from class names, descriptions, exemplar images or combinations, with a module that weights the prompt types. Overlap **partial**: close to E6's fusion; per the search summary, no naming-vs-appearance decomposition or regional data. Read before writing E6.
- New, supporting only: a Sylhet vehicle dataset (Mendeley tx6699m24b, v2, October 2026; 6,989 images, 11 classes incl. CNG and leguna). Not used.
- LexiDet-OVD (2611.29851) came up again; already logged as partial.
