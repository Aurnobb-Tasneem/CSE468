# P2 description website

Volunteers see the kit's crops and write one name-free description per class. The site applies the same rules as
`src/p2_kit.py` (14 CLIP tokens, no own-name words). Nothing is stored on the server: writers download a JSON file and send it.

- Fill in the images and rules (gitignored, licensed): `$env:PYTHONPATH="src"; .venv-ml\Scripts\python src\build_p2_site.py`
- Run locally: `npm install`, set `ACCESS_KEY` in `.env.local`, `npm run build`, `npm start`, open `http://localhost:3468/?key=ACCESS_KEY`
- Host: deploy this folder with the Vercel CLI, **not** from GitHub, because the images are not in git. Set `ACCESS_KEY` in Vercel first.
- Share only `https://<site>/?key=<ACCESS_KEY>`. BNVD's licence is unknown, so the images must not be public. Delete the project when both sets are in.
