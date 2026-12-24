// Reads, splits and searches notes inside the browser. No page elements in here,
// so the same code runs in the tests. The splitting and merging follow kb/*.py.

const CHUNK = 1500, POOL = 50, WORD_WEIGHT = 0.05, PER_FILE = 3, K1 = 1.2, B = 0.75;
export const MIN_SIMILARITY = 0.55;
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

const STOP = new Set(("a about am an and any are as at be been but by can could did do does for from get had has " +
  "have how i if in into is it its me my of on or our should so than that the their them then there these " +
  "they this to up us was we were what when where which who why will with would you your").split(" "));

export function splitText(text, size = CHUNK) {
  text = text.replace(/\r\n?/g, "\n").replace(/[ \t]+/g, " ").replace(/\n{3,}/g, "\n\n").trim();
  const out = [];
  let buf = "";
  for (let para of text.split(/\n\s*\n/)) {
    while (para.length > size) {
      if (buf) out.push(buf);
      buf = "";
      out.push(para.slice(0, size));
      para = para.slice(size);
    }
    if (buf && buf.length + para.length + 2 > size) {
      out.push(buf);
      buf = para;
    } else buf = buf ? `${buf}\n\n${para}` : para;
  }
  if (buf) out.push(buf);
  return out;
}

export function chunkText(path, text) {
  const out = [];
  if (!/\.(md|markdown)$/i.test(path)) {
    splitText(text).forEach((t, i) => out.push({ path, locator: `part ${i + 1}`, text: t }));
    return out;
  }
  let section = "start", docTitle = "";
  for (const part of text.replace(/\r\n?/g, "\n").split(/^(#{1,4} .+)$/m)) {
    if (/^#{1,4} /.test(part)) {
      section = part.replace(/^#+ /, "").trim().slice(0, 80);
      // Keep the note's main title with every section: it often holds the date or topic.
      if (part.startsWith("# ")) docTitle = section;
      else if (docTitle) section = `${docTitle} › ${section}`;
    } else for (const t of splitText(part)) out.push({ path, locator: `§ ${section}`, text: t });
  }
  return out;
}

export function chunkPages(path, pages) {
  return pages.flatMap((page, i) => splitText(page).map((text) => ({ path, locator: `p. ${i + 1}`, text })));
}

export function stem(word) {
  for (const [suffix, keep] of [["ies", "i"], ["ing", ""], ["ed", ""], ["es", ""], ["s", ""]]) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 3 && !word.endsWith("ss")) {
      word = word.slice(0, -suffix.length) + keep;
      break;
    }
  }
  if (word.length > 3 && word.endsWith("e")) return word.slice(0, -1);
  if (word.length > 3 && word.endsWith("y")) return word.slice(0, -1) + "i";
  return word;
}

export function tokenize(text) {
  const words = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  const kept = words.filter((w) => !STOP.has(w));
  return (kept.length ? kept : words).map(stem);
}

const title = (path) => path.split("/").pop().replace(/\.\w+$/, "");
export const embedText = (c) => `${title(c.path)} › ${c.locator}\n${c.text}`;
export const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

export class Brain {
  chunks = [];

  add(chunks) {
    for (const c of chunks) {
      c.counts = new Map();
      const count = (text, weight) => tokenize(text).forEach((t) => c.counts.set(t, (c.counts.get(t) || 0) + weight));
      count(c.text, 1);
      count(`${title(c.path)} ${c.locator}`, 2);
      c.length = [...c.counts.values()].reduce((a, b) => a + b, 0);
      this.chunks.push(c);
    }
  }

  remove(path) {
    this.chunks = this.chunks.filter((c) => c.path !== path);
  }

  byWord(question) {
    const n = this.chunks.length;
    const average = this.chunks.reduce((sum, c) => sum + c.length, 0) / n;
    const score = new Map();
    for (const t of new Set(tokenize(question))) {
      const having = this.chunks.filter((c) => c.counts.has(t));
      const rarity = Math.log(1 + (n - having.length + 0.5) / (having.length + 0.5));
      for (const c of having) {
        const tf = c.counts.get(t);
        const s = (rarity * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * c.length) / average));
        score.set(c, (score.get(c) || 0) + s);
      }
    }
    return [...score].sort((a, b) => b[1] - a[1]).slice(0, POOL);
  }

  byMeaning(vector) {
    return this.chunks.filter((c) => c.vector).map((c) => [c, dot(c.vector, vector)])
      .sort((a, b) => b[1] - a[1]).slice(0, POOL);
  }

  // vector is null when the embedding model is not loaded: keywords alone still work.
  search(question, vector = null, k = 6) {
    const meaning = vector ? this.byMeaning(vector) : [];
    const similarity = meaning.length ? meaning[0][1] : null;
    if (similarity !== null && similarity < MIN_SIMILARITY) return { hits: [], similarity };
    // Similarity plus a small bonus for shared words. See merge() in kb/ask.py.
    const words = this.byWord(question), bestWord = words.length ? words[0][1] : 1;
    const merged = new Map(meaning);
    const floor = meaning.length ? meaning.at(-1)[1] : 0;
    for (const [c, score] of words) {
      const base = merged.get(c) ?? (vector && c.vector ? dot(c.vector, vector) : floor);
      merged.set(c, base + (WORD_WEIGHT * score) / bestWord);
    }
    const perFile = new Map(), hits = [];
    for (const [c] of [...merged].sort((a, b) => b[1] - a[1])) {
      const used = perFile.get(c.path) || 0;
      if (used >= PER_FILE) continue;
      perFile.set(c.path, used + 1);
      hits.push(c);
      if (hits.length === k) break;
    }
    return { hits, similarity };
  }
}

export function sentences(text) {
  return text.split(/(?<=[.!?])\s+(?=[\p{Lu}\p{N}`"“])|\n{2,}|\n(?=\p{Lu})/u).map((s) => s.trim()).filter((s) => /\p{L}/u.test(s));
}

// The sentence closest to the question. Shares of the question's words decide when there is no model.
export async function bestSentence(question, chunk, embed = null, vector = null) {
  const list = sentences(chunk.text).slice(0, 25);
  if (list.length < 2) return list[0] || chunk.text;
  const wanted = new Set(tokenize(question));
  const scores = [];
  for (const s of list) {
    scores.push(embed && vector ? dot(await embed(s), vector)
      : new Set(tokenize(s).filter((t) => wanted.has(t))).size);
  }
  return list[scores.indexOf(Math.max(...scores))];
}
