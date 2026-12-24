// Browser port of tablerag/text.py and tablerag/lookup.py. tests/test_parity.py checks both give the same answers.
(function (root) {
  const STOP = new Set(`a an the of in on at to for by with and or is are was were be been did do does how what which who
whom that this there from as it its has have had than between into when where many much will would per any
some their they his her these those s`.split(/\s+/));

  function stem(w) {
    for (const [suf, keep] of [["ies", "y"], ["sses", "ss"], ["ing", ""], ["ed", ""], ["s", ""]])
      if (w.endsWith(suf) && w.length - suf.length >= 3 && !w.endsWith("ss")) return w.slice(0, -suf.length) + keep;
    return w;
  }
  function tokens(s) {
    s = s.toLowerCase().replace(/[‐‑‒–—−]/g, "-").replace(/’/g, "'").replace(/(\d)\s*-\s*(\d)/g, "$1-$2");
    const out = [];
    for (const t of s.match(/\d+(?:[.,/\-_]\d+)*|[a-zà-ÿ]+/g) || []) {
      if (/^\d/.test(t)) out.push(t.replace(/,/g, ""));
      else if (!STOP.has(t)) out.push(stem(t));
    }
    return out;
  }
  const uniq = a => [...new Set(a)];
  const flat = p => p.split(" > ").join(" ");

  class BM25 {
    constructor(docs, k1 = 1.4, b = 0.6) {
      Object.assign(this, { k1, b, post: new Map(), idf: new Map(), len: [] });
      docs.forEach((d, i) => {
        const tf = new Map(), ts = tokens(d);
        for (const w of ts) tf.set(w, (tf.get(w) || 0) + 1);
        this.len.push(ts.length);
        for (const [w, f] of tf) (this.post.get(w) || this.post.set(w, []).get(w)).push([i, f]);
      });
      const n = docs.length;
      this.avg = this.len.reduce((a, x) => a + x, 0) / Math.max(1, n);
      for (const [w, p] of this.post) this.idf.set(w, Math.log(1 + (n - p.length + 0.5) / (p.length + 0.5)));
      this.top = Math.log(1 + (n + 0.5) / 0.5);
    }
    rank(query, k = 50) {
      const s = new Map();
      for (const w of uniq(tokens(query)))
        for (const [i, f] of this.post.get(w) || [])
          s.set(i, (s.get(i) || 0) + this.idf.get(w) * f * (this.k1 + 1) /
            (f + this.k1 * (1 - this.b + this.b * this.len[i] / this.avg)));
      return [...s.keys()].sort((a, b) => s.get(b) - s.get(a) || a - b).slice(0, k);
    }
  }

  function rowText(t, r) {
    const label = r.group ? `${flat(r.group)}: ${r.label}` : r.label;
    const pairs = r.values.map((v, i) => v && (t.headers[i + 1] ? `${flat(t.headers[i + 1])} = ${v}` : v)).filter(Boolean);
    return `${label} | ${pairs.join("; ")}`;
  }

  const HIGH = /\b(highest|largest|most|biggest|greatest|maximum|top)\b/i;
  const LOW = /\b(lowest|smallest|least|fewest|minimum)\b/i;
  const DIFF = /\b(difference|how (?:many|much) (?:more|fewer|less|higher|lower)|by how (?:much|many)|(?:rise|fall|fell|rose|change|increase|decrease|drop)\w* (?:from|between)|how many percentage points)\b/i;
  const PICK = /^\s*(?:in |for |on |at )?(?:which|what|who)\b/i;
  const ASK_PCT = /\b(percent|percentage|share|proportion)\b|%/i;
  const ASK_NUM = /\bhow many\b|\bnumber of\b/i;
  const HEAD_PCT = /%|\bpercent|\bproportion|\bshare/i;
  const HEAD_NUM = /^(?:.* )?(?:no\.?|n ?=?|number|count|freq\.?)$/i;
  const TOTAL = /\b(total|all|overall|sum|average|other)\b/i;
  const GENERIC = new Set(["number", "percent", "percentage", "share", "rate", "total", "value", "amount", "year", "people"]);
  const SURE = 0.43;

  function number(s) {
    s = s.replace(/[‐‑‒–—−]/g, "-");
    const m = s.match(/^[^\p{L}\p{N}_\-.]*(-?)[^\p{L}\p{N}_.]*(\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?|\d*\.?\d+)/u);
    return m ? parseFloat(m[1] + m[2].replace(/[ ,]/g, "")) : null;
  }
  const decimals = s => { const m = s.match(/\.(\d+)/); return m ? m[1].length : 0; };

  function words(s) {
    const w = new Set(tokens(s));
    for (const x of [...w]) { const m = x.match(/^((?:19|20)\d\d)[-/]\d{1,4}$/); if (m) w.add("~" + m[1]); }
    return w;
  }
  function unit(t, c) {
    const h = flat(t.headers[c]);
    if (HEAD_PCT.test(h)) return "pct";
    if (HEAD_NUM.test(h)) return "num";
    const vals = c ? t.rows.map(r => r.values[c - 1]).filter(Boolean) : [];
    if (vals.length && vals.filter(v => v.includes("%") || /^\(\d+\.\d\)$/.test(v)).length > 0.5 * vals.length) return "pct";
    return /\brate\b|\bCI\b/i.test(h) ? "rate" : "";
  }
  // index of the largest item, first one on ties; keys are arrays compared in order
  function best(items, key) {
    let bi = null, bk = null;
    for (const x of items) {
      const k = key(x);
      if (bk === null || cmp(k, bk) > 0) { bi = x; bk = k; }
    }
    return bi;
  }
  const cmp = (a, b) => { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i]; return 0; };
  const range = n => [...Array(n).keys()];

  class Lookup {
    constructor(tables, bm25) {
      this.tables = tables;
      this.idf = w => (bm25.idf.has(w) ? bm25.idf.get(w) : bm25.top) * (GENERIC.has(w) ? 0.35 : 1);
      this.prep = tables.map(t => ({
        unit: t.headers.map((_, c) => unit(t, c)),
        cap: new Set(tokens(t.caption)),
        heads: t.headers.map(h => words(flat(h))),
        rows: t.rows.map(r => words(r.label)),
        groups: t.rows.map(r => new Set(tokens(r.group))),
      }));
    }
    match(q, label, partial = 0.5) {
      let hit = 0, soft = 0, total = 0;
      for (const w of q) if (label.has(w)) hit += this.idf(w);
      for (const w of q) if (!label.has(w) && label.has("~" + w)) soft += 0.4 * this.idf(w);
      for (const w of label) if (w[0] !== "~") total += this.idf(w);
      total = total || 1;
      return (hit + soft) * (partial + (1 - partial) * Math.min(1, (hit + soft) / total));
    }
    score(q, ti, question) {
      const t = this.tables[ti], p = this.prep[ti];
      const cols = p.heads.map(h => this.match(q, h));
      const ask = ASK_NUM.test(question) ? "num" : ASK_PCT.test(question) ? "pct" : "";
      if (ask && new Set(p.unit.slice(1)).size > 1)
        p.unit.forEach((u, c) => { cols[c] += u === ask ? 2.5 : u ? -2.5 : 0; });
      const rows = t.rows.map((r, i) => {
        const own = this.match(q, p.rows[i], 0.35), group = this.match(q, p.groups[i]);
        const s = own + (own ? 0.9 : 0.5) * group;
        return TOTAL.test(r.label) && s > 0 ? s * 0.8 : s;
      });
      return [cols, rows];
    }
    covered(q, sets) {
      let got = 0, all = 0;
      for (const w of q) {
        const v = this.idf(w);
        all += v;
        if (sets.some(s => s.has(w) || s.has("~" + w))) got += v;
      }
      return got / (all || 1);
    }
    answer(question, ranked, limit = 8) {
      let q = uniq(tokens(question));
      const order = uniq(ranked.map(r => r[0])).slice(0, limit);
      const want = DIFF.test(question) ? "diff" : HIGH.test(question) && PICK.test(question) ? "extreme"
        : LOW.test(question) && PICK.test(question) ? "extreme" : "cell";
      if (want === "extreme") q = q.filter(w => !HIGH.test(w) && !LOW.test(w));
      let top = null;
      order.forEach((ti, place) => {
        const a = this[want](q, ti, question);
        if (!a) return;
        a.score = a.cover * (1 + 0.45 / (1 + place));
        if (!top || a.score > top.score) top = a;
      });
      if (top) top.sure = top.cover >= SURE;
      return top;
    }
    result(q, ti, cells, text, kind, extra = []) {
      const t = this.tables[ti], p = this.prep[ti], sets = [p.cap, ...extra];
      for (const [r, c] of cells) sets.push(p.rows[r], p.groups[r], p.heads[c + 1]);
      return { answer: text, table: ti, cells, kind, cover: this.covered(q, sets), doc: t.doc, page: t.page };
    }
    cell(q, ti, question) {
      const t = this.tables[ti], [cols, rows] = this.score(q, ti, question);
      let b = null;
      t.rows.forEach((r, i) => r.values.forEach((v, c) => {
        if (!v) return;
        const s = rows[i] + cols[c + 1] - 0.01 * c - (number(v) === null ? 0.6 : 0);
        if (!b || s > b[0]) b = [s, i, c, v];
      }));
      return b && this.result(q, ti, [[b[1], b[2]]], b[3], "cell");
    }
    extreme(q, ti, question) {
      const t = this.tables[ti], p = this.prep[ti];
      const sign = HIGH.test(question) && !LOW.test(question) ? 1 : LOW.test(question) ? -1 : 1;
      const [cols, rows] = this.score(q, ti, question), n = t.headers.length - 1;
      if (n < 1) return null;
      const years = range(n).filter(c => /\b(?:19|20)\d\d\b/.test(t.headers[c + 1]));
      if (/\b(?:which|what) (?:\w+ )?year\b/i.test(question) && years.length >= 3) {
        const i = best(range(rows.length), i => [rows[i], -i]);
        const v = years.filter(c => number(t.rows[i].values[c]) !== null);
        if (!v.length) return null;
        const c = best(v, c => [sign * number(t.rows[i].values[c]), -c]);
        return this.result(q, ti, [[i, c]], t.headers[c + 1], "extreme");
      }
      const numeric = range(n).filter(c => t.rows.filter(r => number(r.values[c]) !== null).length >= 2);
      if (!numeric.length) return null;
      const c = best(numeric, c => [cols[c + 1], -c]);
      const v = range(rows.length).filter(i => t.rows[i].label && !TOTAL.test(t.rows[i].label) && number(t.rows[i].values[c]) !== null);
      if (v.length < 2) return null;
      const i = best(v, i => [sign * number(t.rows[i].values[c]), -i]);
      return this.result(q, ti, [[i, c]], t.rows[i].label, "extreme", [p.heads[0]]);
    }
    diff(q, ti, question) {
      const t = this.tables[ti], p = this.prep[ti], [cols, rows] = this.score(q, ti, question);
      const n = t.headers.length - 1, val = (i, c) => number(t.rows[i].values[c]);
      let b = null;
      const offer = (x, y, s) => { if (val(...x) !== null && val(...y) !== null && (!b || s > b[0])) b = [s, x, y]; };
      const topR = range(rows.length).sort((x, y) => rows[y] - rows[x] || x - y).slice(0, 6);
      const topC = range(n).sort((x, y) => cols[y + 1] - cols[x + 1] || x - y).slice(0, 8);
      const own = (x, y) => q.reduce((s, w) => s + (x.has(w) && !y.has(w) ? this.idf(w) : 0), 0);
      for (const i of topR) for (const c of topC) {
        for (const j of topR) if (j !== i) {
          const gain = Math.min(own(p.rows[i], p.rows[j]), own(p.rows[j], p.rows[i]));
          if (gain > 0) offer([i, c], [j, c], rows[i] + rows[j] + cols[c + 1] + gain);
        }
        for (const d of topC) if (d !== c) {
          const gain = Math.min(own(p.heads[c + 1], p.heads[d + 1]), own(p.heads[d + 1], p.heads[c + 1]));
          if (gain > 0) offer([i, c], [i, d], rows[i] + cols[c + 1] + cols[d + 1] + gain);
        }
      }
      if (!b) return null;
      const x = t.rows[b[1][0]].values[b[1][1]], y = t.rows[b[2][0]].values[b[2][1]];
      const places = Math.max(decimals(x), decimals(y));
      const text = Math.abs(number(x) - number(y)).toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places });
      return Object.assign(this.result(q, ti, [b[1], b[2]], text, "difference"), { parts: [x, y] });
    }
  }

  class Engine {
    constructor(data) {
      this.data = data;
      this.chunks = [];
      // same order as tablerag/index.py: each document's prose, then its table rows
      const byDoc = new Map();
      data.prose.forEach(c => (byDoc.get(c.doc) || byDoc.set(c.doc, []).get(c.doc)).push(c));
      const tablesOf = new Map();
      data.tables.forEach((t, i) => (tablesOf.get(t.doc) || tablesOf.set(t.doc, []).get(t.doc)).push(i));
      for (const d of data.docs) {
        for (const c of byDoc.get(d) || []) this.chunks.push(c);
        for (const i of tablesOf.get(d) || [])
          data.tables[i].rows.forEach((r, k) => this.chunks.push({ doc: d, page: data.tables[i].page, table: i, row: k,
            text: `${data.tables[i].caption} | ${rowText(data.tables[i], r)}` }));
      }
      this.bm25 = new BM25(this.chunks.map(c => c.text));
      this.plain = new BM25(data.plain.map(c => c.text));
      this.lookup = new Lookup(data.tables, this.bm25);
    }
    rank(q, k = 30) { return this.bm25.rank(q, 50).slice(0, k); }
    ask(q) {
      const hits = this.rank(q).map(i => this.chunks[i]);
      return this.lookup.answer(q, hits.filter(h => h.table !== undefined).map(h => [h.table, h.row]));
    }
    askPlain(q) { const i = this.plain.rank(q, 1)[0]; return i === undefined ? null : this.data.plain[i]; }
  }
  root.TableRAG = { Engine, tokens, number };
  if (typeof module !== "undefined") module.exports = root.TableRAG;
})(typeof window === "undefined" ? globalThis : window);
