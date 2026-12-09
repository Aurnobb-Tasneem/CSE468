# P2 writing guide (for the three writers)

You write one short **visual description** per vehicle class. Detectors will be prompted with your description **instead of the vehicle's name**. This tests whether they can find a vehicle from what it looks like.

## Rules
1. **Work alone.** Do not look at, discuss or share the other writers' descriptions until all three are submitted. Independence is what makes the inter-annotator check valid.
2. **Look only at the crops in the kit** (`crops/<class>/`, 12 training images per class). Don't look at other dataset images.
3. **No names.** Don't use the class name, a nickname or a brand: no "CNG", "leguna", "rickshaw", "bus", "car", "tempo", "tuk-tuk", "Toyota".
4. **Describe what you see:** shape, size, number of wheels, cabin/body type, typical colour, roof, open or closed sides, what it carries.
5. **Short:** at most 14 tokens (roughly 10–12 words), because OWLv2 cuts off anything longer. The checker counts for you.
6. One description per class, in English, as a noun phrase (no full sentence needed).

Example (not a real class answer): `small green three-wheeled vehicle with a metal cage cabin`

## Steps
1. Copy `template.json` to `<your-first-name>.json` and put your name in `"writer"`.
2. Fill every class in `"descriptions"`. The keys are RSUD20K's label names; the crops folder for each key shows what it means. "person" is included as a reference class.
3. Check your file (from the repo folder):
   ```powershell
   $env:PYTHONPATH="src"; .venv-ml\Scripts\python src\p2_kit.py check path\to\yourname.json
   ```
   Fix anything marked FAIL and re-run until it says "all descriptions pass". No repo on your machine? Send the file to the group lead, who runs the check and tells you what to fix (without showing you other writers' files).
4. Send your file to the group lead **only**. It will be stored in `prompts/p2_drafts/` after all three are in.

## Second kit: five BNVD-only classes (added 2026-12-09)
`p2_kit_bnvd.zip` has crops for Bhotbhoti, Easybike, PowerTiller, ShoppingVan (a street vendor's cart) and Wheelbarrow, taken from BNVD's few-shot pool only. Same rules and steps: copy `template_bnvd.json` to `<your-first-name>_bnvd.json`, fill it, run the same check command on it, and send it to the group lead with your first file. Two crops with wrong labels (a subtitle overlay, a police vehicle) were left out, so PowerTiller and ShoppingVan show 11 crops.
