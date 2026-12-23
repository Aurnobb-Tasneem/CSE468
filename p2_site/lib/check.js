// Same rules as src/p2_kit.py: at most maxTokens CLIP tokens, and none of the class's own names.
// Token counting is CLIP's byte-pair encoding, using OWLv2's own merges.txt.
const PATTERN = /'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu;

// GPT-2/CLIP map from bytes to printable characters, which merges.txt is written in.
const BYTE = (() => {
  const map = [];
  let extra = 0;
  for (let b = 0; b < 256; b++) {
    const printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    map.push(String.fromCharCode(printable ? b : 256 + extra++));
  }
  return map;
})();

export function parseMerges(text) {
  return new Map(text.split(/\r?\n/).filter((l) => l && !l.startsWith("#version")).map((l, i) => [l, i]));
}

export function countTokens(text, ranks) {
  let total = 0;
  for (const word of text.normalize("NFC").toLowerCase().match(PATTERN) ?? []) {
    let parts = [...new TextEncoder().encode(word)].map((b) => BYTE[b]);
    parts[parts.length - 1] += "</w>";
    while (parts.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        const rank = ranks.get(parts[i] + " " + parts[i + 1]) ?? Infinity;
        if (rank < best) [best, at] = [rank, i];
      }
      if (at < 0) break;
      parts.splice(at, 2, parts[at] + parts[at + 1]);
    }
    total += parts.length;
  }
  return total;
}

export function bannedWords(text, banned) {
  return banned.filter((w) => new RegExp(`(?<![\\p{L}\\p{N}_])${w}(?![\\p{L}\\p{N}_])`, "iu").test(text));
}
