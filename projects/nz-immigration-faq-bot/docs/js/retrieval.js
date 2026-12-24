// Hybrid retrieval in plain JavaScript. Mirrors faqbot/retrieve.py.
const STOP = new Set(
  "a an and are as at be by can do does for from how i if in is it me my of on or the to what when which who will with you your".split(" "),
);

export function tokens(s) {
  return (s.toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter((w) => !STOP.has(w))
    .map((w) => (w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w));
}

export const searchText = (c) => `${c.title}. ${c.heading}\n${c.text}`;

export class BM25 {
  constructor(texts, k1 = 1.5, b = 0.75) {
    this.k1 = k1;
    this.b = b;
    this.df = new Map();
    this.docs = texts.map((t) => {
      const tf = new Map();
      const words = tokens(t);
      for (const w of words) tf.set(w, (tf.get(w) || 0) + 1);
      for (const w of tf.keys()) this.df.set(w, (this.df.get(w) || 0) + 1);
      return { tf, len: words.length };
    });
    this.avg = this.docs.reduce((n, d) => n + d.len, 0) / (this.docs.length || 1);
  }
  idf(w) {
    const n = this.df.get(w) || 0;
    return Math.log(1 + (this.docs.length - n + 0.5) / (n + 0.5));
  }
  rank(query, n = 25) {
    const q = tokens(query);
    return this.docs
      .map((d, i) => {
        let s = 0;
        for (const w of q) {
          const f = d.tf.get(w);
          if (f) s += (this.idf(w) * f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + (this.b * d.len) / this.avg));
        }
        return [i, s];
      })
      .filter((x) => x[1] > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, n)
      .map((x) => x[0]);
  }
  // Share of the question's rare words that a passage contains, 0 to 1.
  coverage(query, i) {
    let hit = 0;
    let all = 0;
    for (const w of new Set(tokens(query))) {
      const v = this.idf(w);
      all += v;
      if (this.docs[i].tf.has(w)) hit += v;
    }
    return all ? hit / all : 0;
  }
}

export function fuse(rankings, k = 60) {
  const score = new Map();
  for (const r of rankings) r.forEach((id, rank) => score.set(id, (score.get(id) || 0) + 1 / (k + rank + 1)));
  return [...score.keys()].sort((a, b) => score.get(b) - score.get(a));
}

export function decodeVectors(b64) {
  const bin = atob(b64);
  const out = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function denseRank(q, vectors, dim, n = 25) {
  const scored = [];
  for (let i = 0; i < vectors.length / dim; i++) {
    let s = 0;
    for (let j = 0; j < dim; j++) s += q[j] * vectors[i * dim + j];
    scored.push([i, s]);
  }
  return scored.sort((a, b) => b[1] - a[1]).slice(0, n).map((x) => x[0]);
}

export const sectionName = (c) => c.heading.replace(/ \(continued\)$/, "");

export const matches = (q, patterns) => patterns.some((p) => new RegExp(p, "i").test(q));

// Swap everyday words for the ones the law uses.
export const expand = (q, terms) =>
  Object.entries(terms).reduce((s, [word, full]) => s.replace(new RegExp(`\\b${word}\\b`, "gi"), full), q);

export class Search {
  constructor(index, models = null) {
    this.index = index;
    this.models = models;
    this.bm25 = new BM25(index.chunks.map(searchText));
    this.vectors = decodeVectors(index.vectors);
  }

  // Returns the best passages. Without models it is keyword search only.
  async find(q, { k = 6, minScore = 0 } = {}) {
    const words = this.bm25.rank(q);
    const { chunks, dim } = this.index;
    if (!this.models) {
      return words.filter((i) => this.bm25.coverage(q, i) >= 0.35).slice(0, k).map((i) => chunks[i]);
    }
    const dense = denseRank(await this.models.embed(q), this.vectors, dim);
    const ids = fuse([words, dense]).slice(0, 25);
    const scores = await this.models.score(q, ids.map((i) => searchText(chunks[i])));
    return ids
      .map((id, j) => ({ ...chunks[id], score: scores[j] }))
      .sort((a, b) => b.score - a.score)
      .filter((c) => c.score >= minScore)
      .slice(0, k);
  }

  // A later part of a split section, with the part before it, so that an
  // opening line such as "unless" is not lost.
  withLead(c) {
    const prev = this.index.chunks[c.id - 1];
    return prev && c.heading !== sectionName(c) && this.sameSection(prev, c) ? { ...c, text: `${prev.text}\n${c.text}` } : c;
  }

  sameSection(a, b) {
    return a.url === b.url && sectionName(a) === sectionName(b);
  }

  // No API key: show the best sections in full, with the matching part marked.
  sections(passages, max = 2) {
    const out = [];
    for (const p of passages) {
      if (out.length === max) break;
      if (out.some((s) => this.sameSection(s.passage, p))) continue;
      if (this.models && p.score < passages[0].score - 4) break;
      let from = p.id;
      let to = p.id;
      const { chunks } = this.index;
      while (from > 0 && this.sameSection(chunks[from - 1], p)) from--;
      while (to < chunks.length - 1 && this.sameSection(chunks[to + 1], p)) to++;
      out.push({ passage: p, parts: chunks.slice(from, to + 1).map((c) => ({ text: c.text, hit: c.id === p.id })) });
    }
    return out;
  }
}
