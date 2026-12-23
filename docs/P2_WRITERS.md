# P2 writing guide (for the two writers)

> **Not used for prompts v1.** On 2026-12-24 the user replaced the human writers with two AI models (docs/decisions.md). Kept for a later human-written set.

You write one short **visual description** per vehicle class. Detectors will be prompted with your description **instead of the vehicle's name**. This tests whether they can find a vehicle from what it looks like.

## Rules
1. **Work alone.** Do not look at, discuss or share the other writer's descriptions until both are submitted. Do not use ChatGPT or any other AI tool. Independence is what makes the inter-annotator check valid.
2. **Look only at the crops in the kit** (one folder per class, 11-13 images each). Don't look at other dataset images.
3. **No names.** Don't use the class name, a nickname or a brand: no "CNG", "leguna", "rickshaw", "bus", "car", "tempo", "tuk-tuk", "Toyota".
4. **Describe what you see:** shape, size, number of wheels, cabin/body type, typical colour, roof, open or closed sides, what it carries.
5. **Short:** at most 14 tokens (roughly 10–12 words), because OWLv2 cuts off anything longer. The checker counts for you.
6. One description per class, in English, as a noun phrase (no full sentence needed).

Example of the style (not one of the classes): `large grey animal with a long trunk and wide flat ears`

## Steps (about 18 short descriptions)
1. Unzip the folder. It has two parts: `part1` (13 classes) and `part2` (5 classes).
2. In `part1`, open `template.json` with Notepad and put your name in `"writer"`.
3. For each class, open its folder in `crops`, look at all the images, and type your description between the empty quotes, e.g. `"bicycle": "your description here",`. Don't change anything else in the file. Folder names use `_` where the file has a space.
4. Do the same in `part2` with `template_bnvd.json`. ShoppingVan is a street vendor's cart.
5. Send both files back to Tasneem **only**. If one is too long or uses a banned name, you will be asked to rewrite it yourself.

The images are for this research only (non-commercial licence). Please don't share them, and delete them when you are done.

## For the project lead
Save the files as `prompts/p2_drafts/<name>.json` and `<name>_bnvd.json`, then check each one:
```powershell
$env:PYTHONPATH="src"; .venv-ml\Scripts\python src\p2_kit.py check prompts\p2_drafts\NAME.json
```
Tell the writer only which rule failed. Never suggest wording or show the other writer's file.
