// Browser copy of graphrag/text.py, entities.Linker and retrieve.py (BM25 + GraphRetriever).
// tests/test_parity.py checks that both give the same ranking for every evaluation question.
(function (root) {
  const STOP = new Set(("a an and are as at be been but by can could do does for from had has have how i if in into is it its " +
    "me my no not of on or our should so such than that the their them then there these they this those to " +
    "up us was we were what when where which while who whose why will with would you your").split(" "));

  function stem(w) {
    if (w.length > 4 && w.endsWith("ies")) return w.slice(0, -3) + "y";
    if (w.length > 4 && /(sses|shes|ches|xes)$/.test(w)) return w.slice(0, -2);
    if (w.length > 3 && w.endsWith("s") && !/(ss|us|is)$/.test(w)) w = w.slice(0, -1);
    for (const suffix of ["ing", "ed"])
      if (w.length > suffix.length + 3 && w.endsWith(suffix)) { w = w.slice(0, -suffix.length); break; }
    return w.length > 4 && w.endsWith("e") ? w.slice(0, -1) : w;
  }

  function tokenize(text) {
    const out = [];
    for (const tok of text.toLowerCase().match(/[a-z0-9]+(?:[.-][a-z0-9]+)*/g) || []) {
      const parts = /[.-]/.test(tok) ? [tok, ...tok.split(/[.-]/)] : [tok];
      for (const p of parts) if (p && !STOP.has(p)) out.push(stem(p));
    }
    return out;
  }

  const sentences = text => text.split(/(?<=[.!?:])\s+(?=[A-Z`"(])|\n+/).map(s => s.trim()).filter(s => s.length > 15);
  const uniqueTerms = text => [...new Set(tokenize(text))].sort();
  const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
  const byKey = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  const add = (map, k, v) => map.set(k, (map.get(k) || 0) + v);
  const top = (scores, k) => [...scores].sort((a, b) => b[1] - a[1] || byKey(a[0], b[0])).slice(0, k).map(x => x[0]);

  function key(surface) {
    const k = surface.toLowerCase().replace(/[\s_-]+/g, "");
    if (k.endsWith("ies") && k.length > 5) return k.slice(0, -3) + "y";
    if (k.endsWith("classes")) return k.slice(0, -2);
    return k.endsWith("s") && !/(ss|us|is)$/.test(k) ? k.slice(0, -1) : k;
  }

  class Linker {
    constructor(entities) {
      this.lookup = new Map(); this.longest = 1;
      for (const [id, e] of Object.entries(entities)) for (const alias of e.aliases) {
        if (!this.lookup.has(key(alias))) this.lookup.set(key(alias), id);
        this.longest = Math.max(this.longest, alias.split(/[\s-]+/).length);
      }
    }
    // Entities in a question, in order. Only questions are linked here; passages are linked in Python.
    find(text) {
      const words = [...text.matchAll(/[A-Za-z0-9][A-Za-z0-9.]*(?:[-/][A-Za-z0-9.]+)*/g)]
        .map(m => [m.index, m.index + m[0].replace(/\.+$/, "").length]);
      const out = [];
      for (let i = 0; i < words.length; i++)
        for (let n = Math.min(this.longest, words.length - i); n > 0; n--) {
          const surface = text.slice(words[i][0], words[i + n - 1][1]);
          if (n > 1 && /[^\w\s./-]|\n/.test(surface)) continue;
          const id = this.lookup.get(key(surface));
          if (!id) continue;
          if (!out.includes(id)) out.push(id);
          i += n - 1;
          break;
        }
      return out;
    }
  }

  class BM25 {
    constructor(chunks) {
      this.k1 = 1.2; this.b = 0.75; this.postings = new Map(); this.lengths = [];
      chunks.forEach((c, i) => {
        const tf = new Map(), doc = tokenize(`${c.title} ${c.title} ${c.heading} ${c.text}`);
        for (const t of doc) add(tf, t, 1);
        this.lengths.push(doc.length);
        for (const [t, n] of tf) { if (!this.postings.has(t)) this.postings.set(t, []); this.postings.get(t).push([i, n]); }
      });
      this.n = chunks.length;
      this.avg = this.lengths.reduce((a, b) => a + b, 0) / this.n;
    }
    idf(t) { const df = (this.postings.get(t) || []).length; return Math.log(1 + (this.n - df + 0.5) / (df + 0.5)); }
    termScores(query) {
      const out = new Map();
      for (const t of uniqueTerms(query)) {
        const w = this.idf(t);
        for (const [i, tf] of this.postings.get(t) || []) {
          if (!out.has(i)) out.set(i, new Map());
          out.get(i).set(t, w * tf * (this.k1 + 1) / (tf + this.k1 * (1 - this.b + this.b * this.lengths[i] / this.avg)));
        }
      }
      return out;
    }
    scores(query) { return new Map([...this.termScores(query)].map(([i, p]) => [i, [...p.values()].reduce((a, b) => a + b, 0)])); }
  }

  const CONFIG = { seedChunks: 10, entitySeed: 0.5, alpha: 0.5, queryBoost: 3, steps: 10, bridges: 6, fanOut: 30, paths: 20,
    aboutBonus: 4, bridgeBonus: 7, pathShare: 3, rrfK: 10, depth: 60 };

  class GraphRetriever {
    constructor(chunks, graph) {
      this.cfg = CONFIG; this.chunks = chunks; this.entities = graph.entities; this.edges = graph.edges; this.mentions = graph.mentions;
      this.bm25 = new BM25(chunks); this.linker = new Linker(graph.entities);
      this.inChunks = new Map();
      for (const c of chunks) for (const [e, tf] of Object.entries(this.mentions[c.id])) {
        if (!this.inChunks.has(e)) this.inChunks.set(e, []);
        this.inChunks.get(e).push([c.id, tf]);
      }
      this.about = new Map(Object.entries(this.entities).map(([e, d]) => [e, new Set(d.about)]));
      this.evidenceTerms = this.edges.map(e => new Set(e.evidence.slice(0, 8).flatMap(x => tokenize(x[1]))));
    }
    plain(query, k = this.cfg.depth) { return top(this.bm25.scores(query), k); }

    walk(query, seeds, named) {
      const { cfg, entities: E } = this, restart = new Map();
      const idfTotal = named.reduce((s, e) => s + E[e].idf, 0), share = named.length ? cfg.entitySeed : 0;
      for (const e of named) add(restart, "e" + e, share * E[e].idf / idfTotal);
      const weights = seeds.map((_, r) => 1 / (r + 1)), wTotal = weights.reduce((a, b) => a + b, 0);
      seeds.forEach((c, r) => add(restart, "c" + c, (1 - share) * weights[r] / wTotal));

      const q = uniqueTerms(query).map(t => [t, this.bm25.idf(t)]), qTotal = q.reduce((s, x) => s + x[1], 0) || 1;
      const near = new Map();
      const link = (a, b, w) => { if (!near.has(a)) near.set(a, new Map()); add(near.get(a), b, w); };
      this.edges.forEach((edge, i) => {
        const match = q.reduce((s, [t, w]) => s + (this.evidenceTerms[i].has(t) ? w : 0), 0) / qTotal;
        const w = (1 + Math.log(edge.evidence.length)) * (1 + cfg.queryBoost * match);
        link(edge.source, edge.target, w * E[edge.target].idf);
        link(edge.target, edge.source, w * E[edge.source].idf);
      });
      const mention = (e, tf) => E[e].idf * (1 + Math.log(tf));
      const outEdges = node => {
        const id = node.slice(1);
        const groups = node[0] === "c"
          ? [Object.entries(this.mentions[id]).map(([e, tf]) => ["e" + e, mention(e, tf)])]
          : [this.inChunks.get(id).map(([c, tf]) => ["c" + c, mention(id, tf)]), [...(near.get(id) || [])].map(([e, w]) => ["e" + e, w])];
        const used = groups.filter(g => g.length);
        return used.flatMap(g => { const sum = g.reduce((s, x) => s + x[1], 0); return g.map(([n, w]) => [n, w / sum / used.length]); });
      };
      const cache = new Map();
      let score = new Map(restart);
      for (let s = 0; s < cfg.steps; s++) {
        const next = new Map();
        for (const [node, mass] of score) {
          if (mass < 1e-7) continue;
          if (!cache.has(node)) cache.set(node, outEdges(node));
          for (const [n, w] of cache.get(node)) add(next, n, cfg.alpha * mass * w);
        }
        for (const [node, mass] of restart) add(next, node, (1 - cfg.alpha) * mass);
        score = next;
      }
      return score;
    }

    pathsThrough(bridge, strength, terms, plain, queryTerms) {
      const { cfg } = this, about = this.about.get(bridge);
      const bonus = c => (about.has(c) ? cfg.aboutBonus : 0);
      const ends = this.inChunks.get(bridge).map(x => x[0]).map(c => [c, round((plain.get(c) || 0) + bonus(c), 9)])
        .sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, cfg.fanOut).map(x => x[0]);
      const vec = ends.map(c => queryTerms.map(t => terms.get(c)?.get(t) || 0)), out = [];
      for (let i = 0; i < ends.length; i++) for (let j = i + 1; j < ends.length; j++) {
        let cover = 0;
        for (let t = 0; t < queryTerms.length; t++) cover += Math.max(vec[i][t], vec[j][t]);
        const total = cover + (bonus(ends[i]) + bonus(ends[j])) / 2 + cfg.bridgeBonus * strength;
        out.push({ score: round(total, 9), a: Math.min(ends[i], ends[j]), b: Math.max(ends[i], ends[j]), bridge });
      }
      return out.sort((x, y) => y.score - x.score || x.a - y.a || x.b - y.b).slice(0, cfg.paths);
    }

    rank(query) {
      const { cfg } = this, terms = this.bm25.termScores(query), plain = this.bm25.scores(query);
      const base = top(plain, cfg.depth), named = this.linker.find(query), queryTerms = uniqueTerms(query);
      const candidates = new Map();
      for (const [node, s] of this.walk(query, base.slice(0, cfg.seedChunks), named))
        if (node[0] === "e" && !named.includes(node.slice(1))) candidates.set(node.slice(1), round(s * this.entities[node.slice(1)].idf, 12));
      const bridges = top(candidates, cfg.bridges);
      const paths = bridges.flatMap(b => this.pathsThrough(b, Math.sqrt(candidates.get(b) / candidates.get(bridges[0])), terms, plain, queryTerms))
        .sort((x, y) => y.score - x.score || x.a - y.a || x.b - y.b || byKey(x.bridge, y.bridge));

      const final = new Map(), via = new Map();
      base.forEach((c, r) => add(final, c, 1 / (cfg.rrfK + r + 1)));
      const p = c => round(plain.get(c) || 0, 9);
      for (const path of paths) for (const c of [path.a, path.b].sort((x, y) => p(y) - p(x) || x - y))
        if (!via.has(c) && via.size < cfg.depth) { add(final, c, cfg.pathShare / (cfg.rrfK + via.size + 1)); via.set(c, path.bridge); }
      for (const [c, s] of final) final.set(c, round(s, 12));
      return { ranked: top(final, cfg.depth), named, bridges, paths, via, base };
    }

    bestSentence(query, text) {
      const q = new Set(tokenize(query)), options = sentences(text);
      const value = s => [...new Set(tokenize(s))].reduce((t, w) => t + (q.has(w) ? this.bm25.idf(w) : 0), 0);
      return options.length ? options.reduce((a, b) => (value(b) > value(a) ? b : a)) : text;
    }
  }

  const api = { GraphRetriever, BM25, Linker, tokenize, sentences };
  if (typeof module !== "undefined") module.exports = api; else root.GraphRAG = api;
})(this);
