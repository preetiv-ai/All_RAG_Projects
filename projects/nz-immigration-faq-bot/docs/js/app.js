import { Search, expand, matches, sectionName } from "./retrieval.js";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const get = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r;
};

let key = "";
let busy = false;

const [index, rules, system, samples] = await Promise.all([
  get("data/index.json").then((r) => r.json()),
  get("data/rules.json").then((r) => r.json()),
  get("data/system_prompt.txt").then((r) => r.text()),
  get("data/samples.json").then((r) => r.json()),
]);
const search = new Search(index);
const day = (iso) => new Date(iso + "T00:00:00").toLocaleDateString("en-NZ", { day: "numeric", month: "long", year: "numeric" });

$("disclaimer").textContent = rules.disclaimer;
const titles = [...new Set(index.chunks.map((c) => c.title))];
$("corpus").textContent = `Source text: ${titles.length > 4 ? `${index.pages} official pages and laws` : titles.join("; ")}. ${index.chunks.length.toLocaleString("en-NZ")} passages.`;
for (const q of samples) {
  const b = el("button", "sample", q);
  b.type = "button";
  b.onclick = () => ask(q);
  $("samples").append(b);
}

function safeLink(url, text) {
  const a = el("a", "", text);
  if (/^https:\/\//.test(url)) a.href = url;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

function mark(n, turn) {
  const b = el("button", "cite", String(n));
  b.type = "button";
  b.setAttribute("aria-label", `Show source ${n}`);
  b.onclick = () => {
    const d = turn.querySelector(`[data-n="${n}"]`);
    d.open = true;
    d.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };
  return b;
}

function sourceList(passages, used) {
  const box = el("div", "sources");
  box.append(el("h3", "", "Sources"));
  used.forEach((i, n) => {
    const p = passages[i];
    const d = el("details");
    d.dataset.n = n + 1;
    const s = el("summary");
    s.append(el("span", "num", String(n + 1)), el("span", "", p.heading ? `${sectionName(p)}, ${p.title}` : p.title));
    const foot = el("p", "meta");
    foot.append(safeLink(p.url, "Open the official text"), ` Copied ${day(p.fetched)}`);
    d.append(s, el("blockquote", "", p.text), foot);
    box.append(d);
  });
  return box;
}

function notice(text, link) {
  const p = el("p", "advice", text + " ");
  p.append(safeLink(link.url, link.label));
  return p;
}

// parts: [{text, sources: [passage index]}]
function renderWritten(body, parts, passages, turn) {
  const used = [];
  const p = el("div", "written");
  for (const part of parts) {
    p.append(part.text.replace(/\*\*/g, ""));
    for (const i of part.sources) {
      if (!used.includes(i)) used.push(i);
      p.append(mark(used.indexOf(i) + 1, turn));
    }
  }
  body.append(p);
  if (used.length) body.append(sourceList(passages, used));
}

function renderQuoted(body, passages, weak) {
  body.append(el("p", "lead", weak || !(passages[0].score >= rules.weak_score) ? rules.weak_notice : "The official text that best matches your question:"));
  for (const { passage, parts } of search.sections(passages)) {
    const box = el("section", "quoted");
    const quote = el("blockquote");
    quote.tabIndex = 0;
    for (const part of parts) quote.append(el("p", part.hit && parts.length > 1 ? "hit" : "", part.text));
    const foot = el("p", "meta");
    foot.append(safeLink(passage.url, passage.title), ` Copied ${day(passage.fetched)}`);
    box.append(el("h3", "", sectionName(passage)), quote, foot);
    body.append(box);
    const hit = quote.querySelector(".hit");
    if (hit) quote.scrollTop = hit.offsetTop - quote.offsetTop - 8;
  }
}

async function ask(q) {
  q = q.trim();
  if (!q || busy) return;
  busy = true;
  $("send").disabled = true;
  $("intro").hidden = true;
  const turn = el("article", "turn");
  const body = el("div", "answer");
  const wait = el("p", "wait", "Searching the source text");
  body.append(wait);
  turn.append(el("h2", "", q), body);
  $("log").append(turn);
  turn.scrollIntoView({ block: "start", behavior: "smooth" });
  $("q").value = "";
  try {
    const query = expand(q, rules.expand);
    const passages = await search.find(query, { minScore: rules.min_score });
    let parts = null;
    let error = "";
    if (passages.length && key) {
      wait.textContent = "Claude is writing an answer from the source text";
      const claude = await import("./claude.js");
      try {
        parts = await claude.askClaude({ key, system, question: q, passages: passages.map((p) => search.withLead(p)) });
      } catch (e) {
        error = claude.explainError(e);
      }
    }
    wait.remove();
    if (matches(q, rules.advice_patterns)) body.append(notice(rules.advice_notice, rules.advice_link));
    const gap = matches(q, rules.gap_patterns);
    if (gap) body.append(notice(rules.gap_notice, rules.not_found_link));
    if (error) body.append(el("p", "error", `${error} Showing the source text instead.`));
    if (parts?.length) renderWritten(body, parts, passages, turn);
    else if (passages.length) renderQuoted(body, passages, gap);
    else {
      const none = el("p", "", rules.not_found + " ");
      none.append(safeLink(rules.not_found_link.url, rules.not_found_link.label));
      body.append(none);
    }
  } catch (e) {
    wait.remove();
    body.append(el("p", "error", `Something went wrong: ${e.message}`));
  } finally {
    busy = false;
    $("send").disabled = false;
  }
}

$("form").onsubmit = (e) => {
  e.preventDefault();
  ask($("q").value);
};
$("key").oninput = () => {
  key = $("key").value.trim();
  $("mode").textContent = key ? "Answers written by Claude" : "Source text only";
};
$("send").disabled = false;

import("./models.js")
  .then((m) => m.loadModels((mb) => ($("status").textContent = `Keyword search is ready. Loading the search models: ${mb.toFixed(0)} MB`)))
  .then((models) => {
    search.models = models;
    $("status").textContent = "Search: keywords, meaning and reranking";
    document.documentElement.dataset.search = "full";
  })
  .catch((e) => {
    console.warn(e);
    $("status").textContent = "Search: keywords only, because the search models didn't load";
    document.documentElement.dataset.search = "keyword";
  });
