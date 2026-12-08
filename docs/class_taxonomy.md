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
