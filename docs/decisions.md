# Decisions

Dated record of protocol decisions, dataset choices and any change to frozen items (with reason).

## 2026-12-09: Using teammates' Kaggle GPU quota
Kaggle quota is per account, and Kaggle's terms do not allow sharing account credentials. So teammates' API tokens are **not** copied into this repo or onto this machine. Instead, a teammate runs the same `kaggle/push.py` from their own machine with their own credentials (or Claude Code running on their machine does), and the outputs are committed to this repo. Each run's account is logged in `docs/gpu_log.md`.

## 2026-12-09: Bangladesh dataset check (nothing downloaded yet)
Checked with the Kaggle CLI (`kaggle datasets list/files/download -f`). Only class-list files were fetched. Each dataset can be attached to Kaggle kernels via `dataset_sources`, so the large image sets never need to be downloaded locally.

| Dataset | Kaggle ref | Size | License (as stated on Kaggle) | Format | Classes |
|---|---|---|---|---|---|
| RSUD20K | hasibzunair/rsud20k-bangladesh-road-scene-understanding (uploaded by a paper author) | 10.97 GB | CC BY-NC 4.0 | YOLO txt, official train/val/test | 13: person, rickshaw, rickshaw van, auto rickshaw, truck, pickup truck, private car, motorcycle, bicycle, bus, micro bus, covered van, human hauler |
| BNVD (Bangladeshi Native Vehicle Dataset) | sahabipin/bangladeshi-native-vehicle-dataset | 6.51 GB | **unknown**: must be resolved before use in a public benchmark | YOLO (data.yaml) | 17: Bicycle, Bus, Bhotbhoti, Car, CNG, Easybike, Leguna, Motorbike, MPV, Pedestrian, Pickup, PowerTiller, Rickshaw, ShoppingVan, Truck, Van, Wheelbarrow (17,326 images, 81,542 boxes, per its AnnotationsDetails.txt) |
| Poribohon-BD | hridoyyahmed/poribohon-bd (Roboflow export) | 0.35 GB | CC0 on Kaggle; Roboflow source says CC BY 4.0 (treat as CC BY 4.0) | YOLOv8, **images stretched to 640×640** | 10: bicycle, bike, bus, car, cng, easybike, leguna, rickshaw, truck, van (5,205 images) |
| DhakaAI | rifat963/dhakaai-dhaka-based-traffic-detection-dataset | 1.54 GB | GPL-2.0 (as tagged by the Kaggle uploader, not the original organisers) | Pascal VOC (to confirm) | to confirm |

**Proposed:** RSUD20K is the primary Bangladesh dataset: largest, published, official splits, clear license, and the only one with a published Grounding DINO baseline (~9 mAP). BNVD is secondary, because it is the only one with easybike, leguna and CNG labelled separately at scale; its license must be resolved first. Poribohon-BD's stretched images distort vehicle shape, which matters for an appearance study, so it is used at most as a sanity check. DhakaAI's licence provenance is unclear.
**Status:** proposal, awaiting the user's OK.

## 2026-12-09: Proposed split protocol for RSUD20K (proposal, not frozen)
RSUD20K ships official train/val/test splits. Proposal:
- `test` = official test (locked until week 6);
- `dev` = official val;
- `fewshot_pool` = a seeded sample from official train; the supervised upper bound trains on official train.

Keeping the official splits makes our numbers directly comparable to the published RSUD20K baselines. The split file lists are written to `splits/` once the audit confirms there are no cross-split near-duplicates. If there are, the duplicates are removed from dev and test, and the counts are logged.
