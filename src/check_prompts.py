"""Check a prompt set: every text prompt must fit OWLv2's limit (<= 14 CLIP tokens, decisions.md 2026-12-09),
except P5 (Bangla script): a Bangla name cannot be shortened, so over-limit P5 is a WARN, meaning OWLv2 would
truncate it (proposal in decisions.md: those OWLv2 P5 cells are reported as "truncated", not scored).
Also warns when two classes share one prompt string (they collide in full-vocabulary mode). Exits 1 on FAIL.
Run: python src/check_prompts.py prompts/v1_draft.json"""
import json
import sys
from pathlib import Path

MAX_TOKENS = 14


def texts(entry):
    for cond, v in entry.items():
        if cond.startswith(("P", "C")):
            for s in (v if isinstance(v, list) else [v]):
                yield cond, s


def main(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/owlv2-base-patch16-ensemble",
                                        revision="cfd3195ba4ea9592eec887ded089f4c08eff231d")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bad, seen = 0, {}
    for cls, entry in data["classes"].items():
        for cond, s in texts(entry):
            n = len(tok(s, add_special_tokens=False)["input_ids"])
            prob = "" if s.strip() and n <= MAX_TOKENS else ("empty" if not s.strip() else f"{n} > {MAX_TOKENS} tokens")
            tag = "ok  " if not prob else ("WARN" if cond == "P5" and s.strip() else "FAIL")
            bad += tag == "FAIL"
            other = seen.setdefault((cond, s.lower()), cls)
            if other != cls:
                tag, prob = ("WARN" if tag == "ok  " else tag), prob + f" same {cond} string as {other!r}"
            print(f"{tag} {cls:13} {cond:3} {n:2}  {s} {prob}")
    print(f"\n{bad} problem(s)" if bad else "\nall prompts pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
