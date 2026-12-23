// Compares the site's checks with cases exported from the Python checker: node lib/check.test.mjs cases.json
import { readFileSync } from "node:fs";
import { bannedWords, countTokens, parseMerges } from "./check.js";
const ranks = parseMerges(readFileSync(new URL("../public/merges.txt", import.meta.url), "utf8"));
const classes = JSON.parse(readFileSync(new URL("./classes.json", import.meta.url))).classes;
const cases = JSON.parse(readFileSync(process.argv[2]));
const bad = cases.filter((c) => countTokens(c.t, ranks) !== c.n
  || bannedWords(c.t, classes.find((x) => x.key === c.k).banned).join() !== c.h.join());
console.log(`${cases.length - bad.length}/${cases.length} match`, bad.slice(0, 5));
process.exit(bad.length ? 1 : 0);
