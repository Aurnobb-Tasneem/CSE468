"""Name-familiarity proxy 1: how often each candidate class name appears in public image captions.

Corpora: COCO captions (train2017) and Conceptual Captions 3M (train, Hugging Face parquet).
Counts are whole-word (plural -s/-es included), case-insensitive, and reported per million captions. A name that is rare
in captions is one the text encoders have likely seen little of (cf. Parashar et al. 2024).

Run (Kaggle CPU):  python src/name_freq.py --out results/{run_id} [--prompts prompts/v1_draft.json,prompts/v1_india_draft.json]
(--prompts adds every Latin-script P0/P1/P6/C1 string of those prompt files to TERMS.)
Out: name_freq.csv (term, corpus, count, n_captions, per_million), meta.json
"""
import argparse
import csv
import io
import json
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

COCO_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CC3M = "google-research-datasets/conceptual_captions"
CC3M_FILES = ["unlabeled/train-00000-of-00002.parquet", "unlabeled/train-00001-of-00002.parquet"]

# Candidate names (source labels, generic categories, local names). Probes for measurement,
# not the frozen prompt set.
TERMS = [
    "car", "motorcycle", "motorbike", "bicycle", "person", "bus", "truck", "lorry", "pickup", "pickup truck",
    "microbus", "minibus", "micro bus", "covered van", "van", "rickshaw", "cycle rickshaw", "rickshaw van",
    "auto rickshaw", "autorickshaw", "tuk tuk", "cng", "baby taxi", "easybike", "easy bike", "e-rickshaw",
    "leguna", "human hauler", "tempo", "bhotbhoti", "nosimon", "power tiller", "wheelbarrow", "shopping van",
    "blicket", "dax",
]


def prompt_terms(paths):
    """Lower-cased Latin-script P0/P1/P6/C1 strings of the given prompt files (local-script P5 cannot occur in captions)."""
    out = set()
    for p in paths:
        for entry in json.loads(Path(p).read_text(encoding="utf-8"))["classes"].values():
            for cond in ("P0", "P1", "P6", "C1"):
                v = entry.get(cond) or []
                out.update(s.lower() for s in (v if isinstance(v, list) else [v]) if s.isascii())
    return out


def count(captions, terms):
    caps = captions.str.lower()
    return {t: int(caps.str.contains(rf"(?<![\w-]){re.escape(t)}(?:e?s)?(?![\w-])", regex=True).sum()) for t in terms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="")
    args = ap.parse_args()
    terms = sorted(set(TERMS) | prompt_terms([p for p in args.prompts.split(",") if p]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(COCO_ZIP).read()))
    coco = pd.Series([a["caption"] for a in json.loads(z.read("annotations/captions_train2017.json"))["annotations"]])

    from huggingface_hub import dataset_info, hf_hub_download
    rev = dataset_info(CC3M).sha
    cc3m = pd.concat([pd.read_parquet(hf_hub_download(CC3M, f, repo_type="dataset", revision=rev))["caption"]
                      for f in CC3M_FILES], ignore_index=True)

    rows = []
    for corpus, caps in [("coco_captions_train2017", coco), ("cc3m_train", cc3m)]:
        for t, c in count(caps, terms).items():
            rows.append({"term": t, "corpus": corpus, "count": c, "n_captions": len(caps),
                         "per_million": round(c / len(caps) * 1e6, 2)})
        print(corpus, len(caps), flush=True)
    with open(out / "name_freq.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    commit = Path(__file__).resolve().parent.parent / "COMMIT"
    (out / "meta.json").write_text(json.dumps({
        "script": "src/name_freq.py", "coco_zip": COCO_ZIP, "cc3m": CC3M, "cc3m_revision": rev, "cc3m_files": CC3M_FILES, "prompts": args.prompts, "n_terms": len(terms),
        "commit": commit.read_text().strip() if commit.exists() else
        subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}, indent=1))
    print(pd.DataFrame(rows).pivot(index="term", columns="corpus", values="per_million").to_string())


if __name__ == "__main__":
    main()
