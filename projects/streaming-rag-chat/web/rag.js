// The static demo: the same search and quoting as app/retriever.py and
// app/generators.py, run in the browser so the page works on GitHub Pages.
// tests/test_parity.py checks that both versions agree.
const K1 = 1.5, B = 0.75, MIN_COVERAGE = 0.3;
const NOT_COVERED = "The documents don't cover that question.";
const STOPWORDS = new Set(("a about after all an and any are as at be been before but by can could did do does for from " +
  "get give had has have how i if in into is it its just like make me my need not of on or our " +
  "please say should show so some tell than that the their them then there these they thing this " +
  "those to up us use used using want was we were what when where which who why will with work " +
  "would you your explain mean between difference vs big good best many much").split(" "));
const FOLLOW_UP = /\b(it|its|that|this|they|them|those|these|one|more|else)\b/i;

function stem(word) {
  for (const ending of ["ing", "ed", "es", "s"]) {
    if (word.endsWith(ending) && word.length - ending.length >= 4 && !word.endsWith("ss")) {
      word = word.slice(0, -ending.length);
      break;
    }
  }
  return word.endsWith("e") && word.length > 4 ? word.slice(0, -1) : word;
}

export const tokenize = (text) =>
  (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter((w) => !STOPWORDS.has(w)).map(stem);

export function searchQuery(question, history) {
  if (history.length && (FOLLOW_UP.test(question) || tokenize(question).length < 2)) {
    return `${history.at(-1)} ${question}`;
  }
  return question;
}

export class Retriever {
  constructor(chunks) {
    this.chunks = chunks;
    this.counts = chunks.map((c) => {
      const counts = new Map();
      for (const t of tokenize(`${c.title} ${c.section} ${c.text}`)) counts.set(t, (counts.get(t) || 0) + 1);
      return counts;
    });
    this.lengths = this.counts.map((c) => [...c.values()].reduce((a, b) => a + b, 0));
    this.average = this.lengths.reduce((a, b) => a + b, 0) / chunks.length;
    this.documentFrequency = new Map();
    for (const c of this.counts) for (const t of c.keys()) this.documentFrequency.set(t, (this.documentFrequency.get(t) || 0) + 1);
  }
  idf(term) {
    const n = this.documentFrequency.get(term) || 0;
    return Math.log(1 + (this.chunks.length - n + 0.5) / (n + 0.5));
  }
  search(query, k = 4) {
    const terms = [...new Set(tokenize(query))];
    const sum = (list) => list.reduce((total, t) => total + this.idf(t), 0);
    const results = [];
    this.counts.forEach((counts, i) => {
      let score = 0;
      for (const term of terms) {
        const tf = counts.get(term);
        if (tf) score += (this.idf(term) * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * this.lengths[i]) / this.average));
      }
      if (score) results.push({ score, i });
    });
    results.sort((a, b) => b.score - a.score || a.i - b.i);
    if (!results.length) return [];
    const best = this.counts[results[0].i];
    if (sum(terms.filter((t) => best.has(t))) / sum(terms) < MIN_COVERAGE) return [];
    return results.slice(0, k).map(({ score, i }) => ({ ...this.chunks[i], score }));
  }
}

export function quoteAnswer(question, passages, retriever) {
  if (!passages.length) return NOT_COVERED;
  const terms = [...new Set(tokenize(question))];
  const scored = [];
  passages.forEach((passage, index) => {
    const n = index + 1;
    const heading = new Set(tokenize(`${passage.title} ${passage.section}`));
    passage.text.split(/(?<=[.!?])\s+/).forEach((sentence, order) => {
      const words = new Set(tokenize(sentence));
      const score = terms.reduce((s, t) => s + retriever.idf(t) * (words.has(t) ? 1 : heading.has(t) ? 0.5 : 0), 0);
      scored.push({ score: score / Math.sqrt(n), n, order, sentence });
    });
  });
  scored.sort((a, b) => b.score - a.score || a.n - b.n || a.order - b.order);
  const best = scored.slice(0, 4).filter((s) => s.score >= scored[0].score * 0.4);
  best.sort((a, b) => a.n - b.n || a.order - b.order);
  const paragraphs = new Map();
  for (const { n, sentence } of best) paragraphs.set(n, [...(paragraphs.get(n) || []), sentence]);
  return [...paragraphs].map(([n, sentences]) => `${sentences.join(" ")} [${n}]`).join("\n\n");
}

// Returns the same bytes the server would send, so the page has one code path.
export function demoStream(retriever, { question, history }, signal) {
  const encoder = new TextEncoder();
  const wait = (ms) => new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });
  return new ReadableStream({
    async start(controller) {
      const send = (event, data) =>
        controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
      try {
        const started = performance.now();
        const query = searchQuery(question, history.filter((t) => t.role === "user").map((t) => t.content));
        const passages = retriever.search(query);
        send("sources", {
          took_ms: Math.round((performance.now() - started) * 100) / 100,
          query,
          sources: passages.map((p, i) => ({ n: i + 1, ...p, score: Math.round(p.score * 100) / 100 })),
        });
        await wait(360);
        const pieces = quoteAnswer(question, passages, retriever).match(/\s*\S+/g);
        for (const text of pieces) {
          send("token", { text });
          await wait(30);
        }
        send("done", { stop_reason: "end_turn", model: "demo (quotes the documents)", output_tokens: pieces.length });
        controller.close();
      } catch (error) {
        controller.error(error);
      }
    },
  });
}
