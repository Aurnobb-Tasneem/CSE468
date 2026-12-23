"""Fill p2_site/ (the P2 description website) with the crops, the checker's name rules and the tokenizer merges.

Run once before deploying: python src/build_p2_site.py
Reads p2_kit/p2_writer_A.zip, so the site shows exactly the crops in the writer packages.
"""
import json
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from p2_kit import ALIASES, MAX_TOKENS

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "p2_site"
NOTES = {"ShoppingVan": "A street vendor's cart."}

public = SITE / "public"
z = zipfile.ZipFile(ROOT / "p2_kit/p2_writer_A.zip")
classes = []
for part, template in (("part1", "template.json"), ("part2", "template_bnvd.json")):
    for key in json.loads(z.read(f"{part}/{template}"))["descriptions"]:
        prefix = f"{part}/crops/{key.replace(' ', '_')}/"
        images = sorted(n for n in z.namelist() if n.startswith(prefix) and not n.endswith("/"))
        assert len(images) >= 11, (key, len(images))
        for n in images:
            (public / n).parent.mkdir(parents=True, exist_ok=True)
            (public / n).write_bytes(z.read(n))
        classes.append({"key": key, "note": NOTES.get(key, ""), "banned": ALIASES[key], "images": ["/" + n for n in images]})
shutil.copy(hf_hub_download("google/owlv2-base-patch16-ensemble", "merges.txt",
                            revision="cfd3195ba4ea9592eec887ded089f4c08eff231d"), public / "merges.txt")
(SITE / "lib/classes.json").write_text(json.dumps({"maxTokens": MAX_TOKENS, "classes": classes}, indent=1), encoding="utf-8")
print(len(classes), "classes,", sum(len(c["images"]) for c in classes), "images")
