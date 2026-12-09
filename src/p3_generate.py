"""Generate P3 (LLM-written, name-free visual descriptions) by the fixed protocol in prompts/p3_protocol.md.

Run (Kaggle GPU, 2x T4 or one 16 GB+ GPU):
  python src/p3_generate.py --prompts prompts/v1_draft.json --out results/{run_id}
Out: p3.json ({class: description or null}), p3_raw.json (every attempt), meta.json
"""
import argparse
import json
import re
from pathlib import Path

MODEL = ("Qwen/Qwen2.5-VL-7B-Instruct", "main")  # revision resolved to a commit hash in meta.json
MAX_TOKENS = 14
INSTRUCTION = (
    'A common road vehicle in Bangladesh is called "{name}" (a kind of {category}). Describe what it looks like '
    "so that someone who has never heard its name could spot it in a street photo. Answer with one noun phrase "
    "of at most 8 words, without commas. Mention only visible features: size, shape, number of wheels, body or cabin type, "
    "typical colour, what it carries. Do not use the words \"{name}\" or \"{category}\" or any other name, brand "
    "or nickname for this vehicle. Reply with the phrase only.")
ROOT = Path(__file__).resolve().parent.parent
SKIP = {"person"}  # not a vehicle, so the vehicle instruction does not apply; reference class only


def banned(entry):
    v = [entry.get("P0", ""), entry.get("P1", "")] + list(entry.get("P6", []))
    return sorted({s.lower() for s in v if s})


def problems(text, entry, n_tokens):
    hits = [b for b in banned(entry) if re.search(rf"(?<!\w){re.escape(b)}(?!\w)", text, re.I)]
    return ([f"{n_tokens} > {MAX_TOKENS} tokens"] if n_tokens > MAX_TOKENS else []) + \
           ([f"uses a name: {hits}"] if hits else []) + (["empty"] if not text.strip() else [])


def instruction(entry):
    name, cat = entry["P0"], entry.get("P1", "")
    return INSTRUCTION.format(name=name, category=cat if cat.lower() != name.lower() else "road vehicle")


def clean(text):
    return text.strip().strip('"').strip().rstrip(".").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration
    rev = HfApi().model_info(MODEL[0], revision=MODEL[1]).sha
    proc = AutoProcessor.from_pretrained(MODEL[0], revision=rev)
    # ~16.6 GB in fp16: split over the visible GPUs (13 GiB each, leaving room for activations), rest in CPU RAM.
    n_gpu = torch.cuda.device_count()
    max_memory = {**{i: "13GiB" for i in range(n_gpu)}, "cpu": "24GiB"}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL[0], revision=rev, dtype=torch.float16, device_map="auto", max_memory=max_memory).eval()
    placement = sorted({str(v) for v in model.hf_device_map.values()})
    print("GPUs:", n_gpu, "placement:", placement, flush=True)
    clip = AutoTokenizer.from_pretrained("google/owlv2-base-patch16-ensemble",
                                         revision="cfd3195ba4ea9592eec887ded089f4c08eff231d")
    prompts = json.loads((ROOT / args.prompts).read_text(encoding="utf-8"))
    final, raw = {}, {}
    for cls, entry in prompts["classes"].items():
        if cls in SKIP:
            continue
        msgs = [{"role": "user", "content": [{"type": "text", "text": instruction(entry)}]}]
        inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors="pt").to(model.device)
        raw[cls], final[cls] = [], None
        for attempt in range(4):  # greedy, then sampling with seeds 1-3 (protocol)
            kw = {"do_sample": False} if attempt == 0 else {"do_sample": True, "temperature": 0.7}
            torch.manual_seed(attempt)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=40, **kw)
            text = clean(proc.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
            n = len(clip(text, add_special_tokens=False)["input_ids"])
            prob = problems(text, entry, n)
            raw[cls].append({"attempt": attempt, "seed": attempt, "text": text, "clip_tokens": n, "problems": prob})
            print(f"{cls:13} try{attempt} {n:2} tok {'FAIL ' + '; '.join(prob) if prob else 'ok'}  {text}", flush=True)
            if not prob:
                final[cls] = text
                break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "p3.json").write_text(json.dumps(final, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "p3_raw.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
    commit = ROOT / "COMMIT"
    (out / "meta.json").write_text(json.dumps({"model": MODEL[0], "revision": rev, "instruction": INSTRUCTION,
                                               "n_gpu": n_gpu, "placement": placement,
                                               "prompts": args.prompts, "prompts_version": prompts.get("version"),
                                               "commit": commit.read_text().strip() if commit.exists() else ""},
                                              indent=1))


if __name__ == "__main__":
    main()
