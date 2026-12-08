"""Inspect how each detector's text tokenizer splits our class names and Bangla strings.

Matters for H3: a tokenizer that maps Bangla to [UNK] (or to raw byte pieces) cannot
carry the word's meaning. CPU only, no model weights needed.

Run:  .venv/Scripts/python src/tokenizer_check.py
Out:  results/tokenizer_check/tokens.csv  (one row per tokenizer x string)
"""
import csv
import subprocess
from pathlib import Path

from transformers import AutoTokenizer

# Text tokenizer used by each detector family (revision pinned for reproducibility).
# YOLO-World and YOLOE use CLIP-family text encoders with the same CLIP BPE vocabulary as OWLv2;
# confirm against the Ultralytics weights when those wrappers are built.
TOKENIZERS = {
    "grounding-dino (BERT uncased)": ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    "owlv2 (CLIP BPE)": ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"),
}

# Tokenization probes only. These are not the frozen P0/P5 prompts (prompts/v1.json is separate),
# and the Bangla spellings still need a native-speaker check by the group.
STRINGS = [
    ("en", "car"), ("en", "motorcycle"), ("en", "bicycle"), ("en", "person"), ("en", "bus"),
    ("en", "truck"), ("en", "pickup"), ("en", "microbus"), ("en", "covered van"), ("en", "rickshaw"),
    ("en", "rickshaw van"), ("en", "auto rickshaw"), ("en", "human hauler"),
    ("local-latin", "CNG"), ("local-latin", "easybike"), ("local-latin", "leguna"), ("local-latin", "bhotbhoti"),
    ("local-latin", "baby taxi"), ("nonce", "blicket"), ("nonce", "dax"),
    ("bn", "সিএনজি"), ("bn", "রিকশা"), ("bn", "লেগুনা"), ("bn", "ইজিবাইক"), ("bn", "বাস"),
    ("bn", "ট্রাক"), ("bn", "গাড়ি"), ("bn", "মোটরসাইকেল"), ("bn", "সাইকেল"), ("bn", "ভ্যান"), ("bn", "ভটভটি"),
]


def main():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = Path("results/tokenizer_check")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (repo, rev) in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        for kind, s in STRINGS:
            ids = tok(s, add_special_tokens=False)["input_ids"]
            pieces = tok.convert_ids_to_tokens(ids)
            n_unk = sum(i == tok.unk_token_id for i in ids) if tok.unk_token_id is not None else 0
            rows.append({"tokenizer": name, "repo": repo, "revision": rev, "kind": kind, "string": s,
                         "n_tokens": len(ids), "n_unk": n_unk, "chars": len(s),
                         "pieces": " ".join(pieces), "commit": commit})
    with open(out / "tokens.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['tokenizer'][:14]:14} {r['kind']:11} {r['string']:14} tok={r['n_tokens']:2} unk={r['n_unk']}")


if __name__ == "__main__":
    main()
