# Class taxonomy (DRAFT, not frozen)

Status: draft for the user's review, 2026-12-09. Nothing has been run on any dataset yet.
Cell assignments below are **provisional guesses**. CLAUDE.md requires them to be confirmed by measured familiarity proxies (caption-corpus frequency, tokenizer behaviour, name-vs-description embedding similarity; crop similarity to nearest COCO/LVIS class) before freezing.

## Harmonized classes (source label → shared name)

| Shared name | RSUD20K | BNVD | Poribohon-BD | Notes |
|---|---|---|---|---|
| car | private car | Car | car | |
| motorcycle | motorcycle | Motorbike | bike | |
| bicycle | bicycle | Bicycle | bicycle | |
| person | person | Pedestrian | (none) | not a vehicle; keep only as a familiar/familiar reference |
| bus | bus | Bus | bus | |
| microbus | micro bus | MPV | (none) | check that MPV means the same thing as micro bus |
| truck | truck | Truck | truck | |
| pickup | pickup truck | Pickup | (none) | |
| covered van | covered van | (none) | (none) | a box truck; "van" means something different in BD usage |
| rickshaw | rickshaw | Rickshaw | rickshaw | cycle rickshaw |
| rickshaw van | rickshaw van | Van? | van? | pedal cargo van; **must inspect BNVD/Poribohon "Van" images** to confirm |
| CNG | auto rickshaw | CNG | cng | CNG-powered three-wheeler |
| easybike | (merged into auto rickshaw? to check) | Easybike | easybike | battery three-wheeler |
| leguna | human hauler | Leguna | leguna | check that RSUD's "human hauler" = leguna |
| bhotbhoti | (none) | Bhotbhoti | (none) | BNVD only |
| power tiller | (none) | PowerTiller | (none) | BNVD only |
| shopping van | (none) | ShoppingVan | (none) | BNVD only |
| wheelbarrow | (none) | Wheelbarrow | (none) | BNVD only |

Classes with fewer than ~50 test instances get dropped or merged (CLAUDE.md §4), and the reason is logged.

## Draft 2×2 assignment (provisional)

|  | Familiar appearance | Unfamiliar appearance |
|---|---|---|
| **Familiar name** | car, motorcycle, bicycle, person; probably pickup, microbus | bus (Dhaka style), truck (local, painted), rickshaw |
| **Unfamiliar name** | control C1: car, motorcycle, bicycle renamed with nonce words | CNG, leguna, easybike, rickshaw van, bhotbhoti; covered van (familiar words, local meaning) |

Open points for review:
1. Should **covered van** sit under unfamiliar name? Its words are English, but the meaning ("box truck") is local. The text-encoder similarity proxy should decide this.
2. Should **pickup** and **microbus** be familiar/familiar? They are mostly Japanese imports that look like their global counterparts. The crop-similarity proxy should decide this.
3. Should **easybike** be kept separate from CNG? RSUD20K may not separate them. If not, easybike can only be evaluated on BNVD.

## Measured name familiarity, proxy 1: caption frequency (2026-12-09)
Source: [results/name-freq_20261208-2126_575abc5/name_freq.csv](results/name-freq_20261208-2126_575abc5/name_freq.csv). Whole-word counts, plurals included. CC3M train: 3,318,333 captions; COCO captions train2017: 591,753.

| Term | CC3M count | COCO count |
|---|---|---|
| person | 322,674 | 24,873 |
| car | 53,744 | 11,482 |
| truck | 8,018 | 8,315 |
| bus | 6,823 | 13,528 |
| bicycle | 6,732 | 3,075 |
| motorcycle | 4,833 | 9,586 |
| pickup truck | 499 | 322 |
| rickshaw | 385 | 12 |
| auto rickshaw | 76 | 1 |
| minibus | 55 | 2 |
| cng | 3 | 0 |
| covered van | 1 | 1 |
| easybike / easy bike | 0 / 1 | 0 / 0 |
| microbus / micro bus | 0 / 0 | 0 / 1 |
| leguna | 0 | 0 |
| human hauler | 0 | 0 |
| bhotbhoti | 0 | 0 |
| rickshaw van | 0 | 0 |
| blicket, dax (nonce) | 0 | 0 |

Observations (for review; nothing frozen):
1. The name axis is real and large. Familiar names occur thousands of times; the local names occur 0–3 times, the same as the nonce controls.
2. "rickshaw" (385) is intermediate: a familiar word, but rare. "auto rickshaw" (76) is rare, and "cng" is almost absent.
3. **New proposal:** "microbus" (0) and "covered van" (1) have unfamiliar names but probably familiar appearance (a Toyota HiAce-style van; a box truck). If the appearance proxy confirms this, they fill the "unfamiliar name / familiar appearance" cell with **real** classes, alongside the nonce controls. That would make the 2×2 much stronger.
4. Caveat: CC3M captions were hypernymized (proper nouns replaced), but common nouns like these are kept. Counts are corpus proxies, not the detectors' actual training data.

## Visual check of RSUD20K train crops (2026-12-09, 6 crops per class, Claude Code)
A small sample, so these are leads for E5 and the label audit, not findings:
- "micro bus" crops include vehicles that look like SUVs or sedans. Possible overlap or label noise with "private car".
- "human hauler" crops include green and yellow legunas, but also white van-like vehicles. Possible overlap with "micro bus".
- "covered van" = small box trucks; "rickshaw van" = flat pedal cargo carts; "auto rickshaw" = green caged CNGs. These all match the intended meaning.
- Some crops are night shots (headlights only) or near-copies from consecutive frames. The P2 crop step now filters both (commit after 0f15e8a).

## Measured appearance familiarity, proxy v1: crop similarity to COCO prototypes (2026-12-09)
Source: [results/appearance-rsud20k_20261208-2133_9a3a8c0/appearance_sim.csv](results/appearance-rsud20k_20261208-2133_9a3a8c0/appearance_sim.csv). 200 RSUD20K train crops per class vs mean embeddings of 50 COCO val2017 crops per class. Mean of each crop's max cosine to any COCO prototype.

| Class | DINOv2 | CLIP | Nearest COCO class (DINOv2, share of crops) |
|---|---|---|---|
| rickshaw | 0.272 | 0.735 | bicycle (44%) |
| person | 0.318 | 0.761 | handbag (31%) |
| auto rickshaw (CNG) | 0.325 | 0.727 | truck (61%) |
| rickshaw van | 0.334 | 0.752 | bicycle (58%) |
| human hauler (leguna) | 0.353 | 0.721 | truck (70%) |
| truck | 0.365 | 0.685 | truck (95%) |
| pickup truck | 0.369 | 0.729 | truck (76%) |
| covered van | 0.371 | 0.720 | truck (70%) |
| micro bus | 0.374 | 0.736 | car (85%) |
| private car | 0.398 | 0.754 | car (95%) |
| bus | 0.410 | 0.725 | bus (82%) |
| bicycle | 0.507 | 0.796 | bicycle (90%) |
| motorcycle | 0.529 | 0.777 | motorcycle (88%) |

**Verdict: proxy v1 is NOT reliable enough to place classes on the appearance axis.**
- The two encoders barely agree: Spearman ρ = 0.27 (p = 0.36, n = 13); ρ = 0.43 (p = 0.16) without person.
- DINOv2 ranks the local vehicles (rickshaw, CNG, rickshaw van, leguna) as least COCO-like, matching intuition. CLIP's range is compressed (0.69–0.80) and puts truck lowest.
- "person → handbag" shows that mean prototypes are a weak reference for broad classes.
- Absolute values are low even for car (0.40), so domain shift (camera, blur, small distant crops) is mixed in with appearance novelty.
- microbus and covered van sit mid-range (0.37), so the proposal to put them in the "familiar appearance" cell is **not supported yet**.

**Planned v2 (to do before the freeze):** kNN similarity instead of mean prototypes; a within-dataset baseline (score each class relative to RSUD20K car/motorcycle, which absorbs domain shift); crop-size matching; and LVIS vehicle classes added as references.
