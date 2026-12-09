# P3 protocol: LLM-written visual descriptions (DRAFT; frozen together with prompts v1)

**Purpose:** a name-free description written by a language model from its own knowledge (no images), with the same instruction for every class. It is the machine counterpart of P2, which humans write from crops.

**Model:** Qwen2.5-VL-7B-Instruct, text-only (already listed for E6, so P3 adds no new model). Checkpoint and revision are recorded in the output.

**Instruction (identical for every class; only `{name}` and `{category}` change):**

> A common road vehicle in Bangladesh is called "{name}" (a kind of {category}). Describe what it looks like so that someone who has never heard its name could spot it in a street photo. Answer with one noun phrase of at most 8 words, without commas. Mention only visible features: size, shape, number of wheels, body or cabin type, typical colour, what it carries. Do not use the words "{name}" or "{category}" or any other name, brand or nickname for this vehicle. Reply with the phrase only.

`{name}` = P0, `{category}` = P1 from `prompts/v1*.json`. For classes where P0 = P1 (car, bus, ...), the parenthesis reads "(a kind of road vehicle)".

**Skipped:** person (not a vehicle; it is only a reference class).

**Decoding:** greedy (deterministic), max 40 new tokens.

**Validity check** (`src/p3_generate.py`): ≤14 CLIP tokens (the OWLv2 cap), and none of the class's P0, P1 or P6 strings appear (case-insensitive, whole word). On failure, retry with sampling (temperature 0.7) and seeds 1, 2, 3, then stop. Every attempt is logged in `p3_raw.json`. A class still failing after 3 retries is reported as "no valid P3", not hand-fixed.

**What is never done:** editing an output by hand, choosing among valid outputs, or rerunning after looking at detection results.

**Version history.** v0 (2026-12-09, results/p3-generate_20261209-0931_b80748d) said "at most 12 words"; 12 words came out at 15–22 CLIP tokens, so 7/18 classes had no valid P3. v1 (user-approved 2026-12-09) says "at most 8 words, without commas" so the instruction matches the ≤14-token check. Nothing else changed. Both versions are reported.
