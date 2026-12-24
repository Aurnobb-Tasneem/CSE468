# Class taxonomy (Bangladesh FROZEN 2026-12-25; India still draft)

> **Frozen 2x2:** the section "Final Bangladesh 2×2" at the end, approved by the user before any E1 result existed. Earlier tables on this page are the working history.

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
| microbus | micro bus | MPV | (none) | same vehicle: user decision 2026-12-09 |
| truck | truck | Truck | truck | |
| pickup | pickup truck | Pickup | (none) | |
| covered van | covered van | (none) | (none) | a box truck; "van" means something different in BD usage |
| rickshaw | rickshaw | Rickshaw | rickshaw | cycle rickshaw |
| rickshaw van | rickshaw van | Van | van | pedal cargo van; same vehicle: user decision 2026-12-09 |
| CNG | auto rickshaw | CNG | cng | CNG-powered three-wheeler; same vehicle: user decision 2026-12-09 |
| easybike | (merged into auto rickshaw? to check) | Easybike | easybike | battery three-wheeler |
| leguna | human hauler | Leguna | leguna | same vehicle: user decision 2026-12-09 |
| bhotbhoti | (none) | Bhotbhoti | (none) | BNVD only |
| power tiller | (none) | PowerTiller | (none) | BNVD only |
| shopping van | (none) | ShoppingVan | (none) | BNVD only; a street vendor's cart (van-gari): user 2026-12-09 |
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

## Measured appearance familiarity, proxy v2 (2026-12-09)
Source: [results/appearance-v2_20261209-0041_218a668/](../results/appearance-v2_20261209-0041_218a668/) (≤1.66 GPU-h). 200 training crops per class (RSUD20K train; BNVD fewshot_pool) vs 100 COCO val crops per class, all ≥96 px on the short side. kNN with K = 10 over individual COCO crops.

**Reliability, much better than v1:**
- Each encoder's kNN score **replicates across datasets** on the 12 shared classes: DINOv2 ρ = 0.69 (p = 0.013), CLIP ρ = 0.62 (p = 0.031).
- The two encoders agree on BNVD (ρ = 0.73, p = 0.001, n = 17) but still not on RSUD20K (ρ = 0.21, p = 0.49, n = 13).

**Most interpretable signal: does the class's own COCO counterpart win the kNN vote?** Share of crops, DINOv2, RSUD20K / BNVD:

| Class | COCO counterpart | Own-class kNN share (RSUD / BNVD) | Reading |
|---|---|---|---|
| car | car | 0.955 / 0.945 | familiar |
| motorcycle | motorcycle | 0.935 / 0.970 | familiar |
| bicycle | bicycle | 0.875 / 0.930 | familiar |
| **bus** | bus | **0.820 / 0.940** | **familiar to COCO-space encoders** |
| **truck** | truck | **0.795 / 0.890** | **familiar to COCO-space encoders** |
| microbus | (none; nearest car) | car 0.935 / 0.880 | looks like a car |
| pickup | truck (COCO counts pickups as trucks) | car 0.67 / truck 0.57 | mixed |
| covered van | (none) | car 0.53 / not in BNVD | unfamiliar |
| CNG | (none) | nearest car 0.63 / 0.57 | unfamiliar |
| leguna | (none) | nearest car 0.475 / truck 0.625 | unfamiliar |
| easybike | (none) | not in RSUD / car 0.435 | unfamiliar |
| rickshaw | (none) | nearest bicycle 0.44 / 0.445 | unfamiliar |
| rickshaw van | (none) | nearest bicycle 0.38 / 0.645 | unfamiliar |
| bhotbhoti, power tiller, wheelbarrow, shopping van | (none) | BNVD only, max 0.75 | unfamiliar |
| person | person | **nearest is car** (0.35 / 0.345) | proxy fails for person (traffic crops contain vehicles) |

**Contradiction with the provisional 2×2 (reported prominently):** CLAUDE.md's example puts Dhaka **bus** and **truck** in "familiar name / unfamiliar appearance". By this proxy, both are recognised as their COCO class in 80–94% of crops, so their appearance looks *familiar* to these encoders. If the proxy decides the cells, the "familiar name / unfamiliar appearance" cell is left with **rickshaw** (and possibly covered van), which makes it thin.

**Proposed objective rule (user decides at the freeze):** familiar appearance = the class's own COCO counterpart wins the DINOv2 kNN vote in ≥ 75% of crops **in both datasets**. Classes with no COCO counterpart are unfamiliar. Person is excluded from the appearance axis as a reference class. LVIS references (more vehicle types) would sharpen this, but are not done.

## Name familiarity, proxy 1, India names (2026-12-10)
Source: [results/name-freq_20261209-1812_e50a708/name_freq.csv](results/name-freq_20261209-1812_e50a708/name_freq.csv) (80 terms incl. every Latin-script prompt-draft string; the 36 terms of the first run reproduce exactly). CC3M train counts (3.3M captions), COCO in brackets:
- Familiar: bike 4,381 (5,023), van 2,027 (710), scooter 1,823 (659), sedan 449 (16), lorry 282 (9), minivan 100 (25), hatchback 95 (8).
- Rare: auto rickshaw 76 (1), minibus 55 (2), mini truck 4 (1), light commercial vehicle 4 (0).
- Absent: **two-wheeler 0, three-wheeler 0 (1), tempo traveller 0**, chhota hathi 0, goods carrier 0, omni van 0.
- "auto" 488 is polysemous (automatic, automobile), so it cannot stand for the vehicle.

Implications for the India 2×2 (proposals, for the user's review):
1. BMD-45's own labels "Two-wheeler" and "Three-wheeler" are as rare in captions as "leguna". A familiar object (motorcycle) with a rare local name is a natural version of the C1 nonce-word control.
2. Tempo-traveller is an unfamiliar-name class in India (0 occurrences), in addition to the three-wheeler.
3. Same object, two names: "auto rickshaw" (76) vs "CNG" (3). Both rare, so the within-object contrast is smaller than "familiar vs unfamiliar"; E1 will show whether 25× matters.

## Appearance proxy v2, BNVD rerun with fog images (2026-12-10)
Source: [results/appearance-bnvd_20261209-1738_94370af/bnvd/appearance_sim.csv](results/appearance-bnvd_20261209-1738_94370af/bnvd/appearance_sim.csv), same arguments as the first run, but the fewshot_pool now includes the fog images the split-file bug had dropped. RSUD20K is unaffected. DINOv2 own-COCO-class kNN share, old → new: most classes move by ≤0.05. Larger moves:
- **Truck 0.89 → 0.74: now just below the proposed 75% "familiar appearance" threshold.** Under the proposed rule (≥75% in both datasets) truck would flip from familiar to unfamiliar appearance on the strength of a 1-point margin.
- CNG 0.57 → 0.68 (nearest COCO class still car), MPV/microbus 0.88 → 0.94, power tiller 0.59 → 0.63.

**For the freeze review:** a hard 75% cut puts truck on a knife edge. Options: (a) keep 75% and accept truck as unfamiliar on BNVD (then it fails "both datasets" and is unfamiliar overall); (b) use the mean share across datasets; (c) mark classes within ±5 points of the cut as "borderline" and report them separately in E2. Recommendation: (c), decided before any E1 numbers exist.

## Appearance proxy v2, BMD-45 (India, 2026-12-10)
Source: [results/appearance-bmd45_20261209-2055_068d70f/bmd45/appearance_sim.csv](results/appearance-bmd45_20261209-2055_068d70f/bmd45/appearance_sim.csv) (fewshot_pool, crops ≥96 px, up to 200 per class; Bicycle 98, Mini-bus 72, Van 124, Tempo-traveller 136 crops). DINOv2 kNN majority COCO class and its share:
- Familiar (own COCO class ≥75%): MUV/Sedan/Hatchback/SUV → car 0.89–0.98; Two-wheeler → motorcycle 0.94; Bus → bus 0.90; Bicycle → bicycle 0.83; Van → car 0.87.
- **Truck → truck 0.735: borderline again**, as on BNVD (0.74). Truck sits just under the 75% cut in both countries, which strengthens the case for a "borderline" group rather than a hard cut.
- Unfamiliar (no COCO counterpart wins clearly): Three-wheeler → car 0.42 (cf. Bangladesh CNG → car 0.68 on BNVD), LCV → car 0.51, Tempo-traveller → car 0.63, Mini-bus → bus 0.71.

## Appearance cells under the borderline rule (2026-12-10, user decision)
Rule and source: docs/decisions.md (2026-12-10), [results/appearance-cells_e1d5a7d/cells.csv](../results/appearance-cells_e1d5a7d/cells.csv).
- **Familiar:** car, motorcycle, bicycle, bus, in both countries (lowest own-class share 0.82–0.94).
- **Borderline:** truck in both countries (Bangladesh 0.74, India 0.735).
- **Unfamiliar:** everything else, including pickup (its COCO counterpart, truck, does not win the vote in RSUD20K).

Open points for the freeze review:
- **Microbus is "unfamiliar" only because COCO has no microbus class**, yet 88–94% of its crops vote car. If the review maps microbus → car as its counterpart, it becomes familiar. This changes a cell, so it should be settled at the freeze.
- **Minibus (India) has no counterpart yet** (label map "minibus?"). If mapped to bus, its share is 0.708, which is borderline.
- This settles the provisional table's bus and truck question: bus is familiar-appearance by this measure, and truck is borderline, so the "familiar name / unfamiliar appearance" cell holds rickshaw (and rickshaw van, if its name counts as familiar).
- **Decided 2026-12-10:** microbus counts as car → **familiar** appearance (Bangladesh 0.935, India 0.871). Updated output: [results/appearance-cells_e862da9/cells.csv](../results/appearance-cells_e862da9/cells.csv). Minibus is still open.

## Final Bangladesh 2×2 (proposed 2026-12-24, FROZEN 2026-12-25)
Name axis: P0 count in CC3M ≥100 = familiar ([name_freq.csv](../results/name-freq_20261209-1812_e50a708/name_freq.csv)). Appearance axis: the borderline rule ([cells.csv](../results/appearance-cells_e862da9/cells.csv)). Person is a reference class, outside the grid.

| | Familiar appearance | Borderline | Unfamiliar appearance |
|---|---|---|---|
| **Familiar name** | car, motorcycle, bicycle, bus | truck | rickshaw, pickup, wheelbarrow |
| **Unfamiliar name** | microbus; control C1 (nonce names) | | CNG, leguna, easybike, rickshaw van, covered van, bhotbhoti, power tiller, shopping van |
