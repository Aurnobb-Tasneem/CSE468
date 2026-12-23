"""Check a prompt set: every text prompt must fit OWLv2's limit (<= 14 CLIP tokens, decisions.md 2026-12-09),
except P4 (name + P2) and P5 (Bangla script), which cannot be shortened: over-limit is a WARN, meaning OWLv2
truncates it (proposal in decisions.md: those OWLv2 P5 cells are reported as "truncated", not scored).
Also warns when two classes share one prompt string (they collide in full-vocabulary mode). Exits 1 on FAIL.
Run: python src/check_prompts.py prompts/v1_draft.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MAX_TOKENS = 14


def texts(entry):
    """(base condition, sub-condition, text), expanded exactly as the E1 runner does (lists, per-language dicts)."""
    from e1_prompts import expand
    for cond in entry:
        if cond.startswith(("P", "C")):
            for sub, s in expand(entry, cond).items():
                yield cond, sub, s


def main(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/owlv2-base-patch16-ensemble",
                                        revision="cfd3195ba4ea9592eec887ded089f4c08eff231d")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bad, seen = 0, {}
    for cls, entry in data["classes"].items():
        for cond, sub, s in texts(entry):
            n = len(tok(s, add_special_tokens=False)["input_ids"])
            prob = "" if s.strip() and n <= MAX_TOKENS else ("empty" if not s.strip() else f"{n} > {MAX_TOKENS} tokens")
            tag = "ok  " if not prob else ("WARN" if cond in ("P4", "P5") and s.strip() else "FAIL")
            bad += tag == "FAIL"
            other = seen.setdefault((cond, s.lower()), cls)
            if other != cls:
                tag, prob = ("WARN" if tag == "ok  " else tag), prob + f" same {cond} string as {other!r}"
            print(f"{tag} {cls:15} {sub:5} {n:2}  {s} {prob}")
    print(f"\n{bad} problem(s)" if bad else "\nall prompts pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
