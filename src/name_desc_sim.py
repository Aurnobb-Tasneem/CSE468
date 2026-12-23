"""Name-familiarity proxy 3: cosine between a class name's text embedding and a name-free description of it,
inside each detector's own text encoder. A low cosine means the encoder does not place the name near what the
object looks like (CLAUDE.md, section 1). Descriptions: P3 (LLM, generated) now; P2 (two AI writers) when collected.

Encoders: OWLv2's CLIP text tower (pooled text embedding) and Grounding DINO-T's BERT (mean over tokens).
Run (local CPU, a few minutes):
    python src/name_desc_sim.py --prompts prompts/v1_draft.json --desc results/p3-generate_20261209-1522_fd746d3/p3.json --out results/name-desc-sim_p3
Out: name_desc_sim.csv (class, encoder, name, description, cos_name, cos_category), meta.json
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch

ENCODERS = {
    "owlv2-clip": ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d"),
    "gdino-bert": ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
}


def owlv2_encoder():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    repo, rev = ENCODERS["owlv2-clip"]
    proc = Owlv2Processor.from_pretrained(repo, revision=rev)
    model = Owlv2ForObjectDetection.from_pretrained(repo, revision=rev).eval()

    def embed(texts):
        x = proc(text=texts, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            # transformers 5 returns an output object; pooler_output is the projected text embedding (checked)
            return model.owlv2.get_text_features(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).pooler_output
    return embed


def gdino_encoder():
    from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer
    repo, rev = ENCODERS["gdino-bert"]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    bert = AutoModelForZeroShotObjectDetection.from_pretrained(repo, revision=rev).model.text_backbone.eval()

    def embed(texts):
        x = tok(texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            h = bert(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1)  # mean over real tokens
    return embed


def cosines(embed, names, cats, descs):
    e = torch.nn.functional.normalize(embed(names + cats + descs), dim=1)
    n = len(names)
    return (e[:n] * e[2 * n:]).sum(1).tolist(), (e[n:2 * n] * e[2 * n:]).sum(1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--desc", required=True, help="JSON {class: description or null}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    classes = json.loads(Path(args.prompts).read_text(encoding="utf-8"))["classes"]
    desc = {c: d for c, d in json.loads(Path(args.desc).read_text(encoding="utf-8")).items() if d and c in classes}
    cls = sorted(desc)
    names, cats, descs = [classes[c]["P0"] for c in cls], [classes[c]["P1"] for c in cls], [desc[c] for c in cls]
    rows = []
    for enc, make in (("owlv2-clip", owlv2_encoder), ("gdino-bert", gdino_encoder)):
        cn, cc = cosines(make(), names, cats, descs)
        rows += [{"class": c, "encoder": enc, "name": n, "description": d, "cos_name": round(a, 4),
                  "cos_category": round(b, 4)} for c, n, d, a, b in zip(cls, names, descs, cn, cc)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "name_desc_sim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps({**vars(args), "encoders": ENCODERS, "n_classes": len(cls),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}, indent=1))
    for r in sorted(rows, key=lambda r: (r["encoder"], r["cos_name"])):
        print(f"{r['encoder']:10} {r['class']:13} name {r['cos_name']:.3f}  category {r['cos_category']:.3f}  {r['name']!r}")


if __name__ == "__main__":
    main()
