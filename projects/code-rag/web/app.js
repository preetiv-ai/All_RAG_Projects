import * as rag from "./rag.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const $ = (id) => document.getElementById(id);
let retriever, meta, examples = {}, embedder, run = 0;

// Small helper: el("p", {className: "x"}, "text", node). Text is never parsed as HTML.
function el(tag, props, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
const status = (text) => ($("status").textContent = text);

// `name` in backticks becomes <code>.
function rich(text) {
  return text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/).map((part) => {
    if (/^`.+`$/.test(part)) return el("code", {}, part.slice(1, -1));
    if (/^\*\*.+\*\*$/.test(part)) return el("strong", {}, ...rich(part.slice(2, -2)));
    return part;
  });
}

// --- Code panel -------------------------------------------------------------

const TOKENS = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#.*)|\b(def|class|return|if|elif|else|for|while|in|not|and|or|is|None|True|False|try|except|finally|raise|with|as|import|from|yield|lambda|async|await|pass|break|continue|assert|del|global|nonlocal)\b/g;

function highlight(code) {
  const lines = [[]];
  const add = (text, cls) =>
    text.split("\n").forEach((part, i) => {
      if (i) lines.push([]);
      if (part) lines.at(-1).push(cls ? el("span", { className: cls }, part) : part);
    });
  let at = 0;
  for (const m of code.matchAll(TOKENS)) {
    add(code.slice(at, m.index));
    add(m[0], m[1] ? "str" : m[2] ? "com" : "kw");
    at = m.index + m[0].length;
  }
  add(code.slice(at));
  return lines;
}

function showCode(chunk, first, last) {
  const whole = chunk.kind === "function" || chunk.kind === "method";
  const url = `${meta.source}/${chunk.path}#L${first || chunk.start}-L${last || chunk.end}`;
  $("codehead").replaceChildren(
    el("b", {}, chunk.qualname),
    el("span", {}, `${chunk.path}, lines ${chunk.start} to ${chunk.end}. `,
      el("a", { href: url, target: "_blank", rel: "noopener" }, "Open on GitHub")),
    whole ? "" : el("span", {}, "Outline: method bodies are left out, so there are no line numbers.")
  );
  $("lines").replaceChildren(
    ...highlight(chunk.code).map((parts, i) => {
      const n = chunk.start + i;
      return el("div", { className: whole && first && n >= first && n <= last ? "on" : "" },
        el("i", {}, whole ? String(n) : ""), ...parts, parts.length ? "" : " ");
    })
  );
  const mark = $("lines").querySelector(".on");
  $("lines").scrollTop = mark ? mark.offsetTop - $("lines").offsetTop - 60 : 0;
  $("lines").scrollLeft = 0;
}

// On a phone the code sits below the answer, so bring it into view.
function openCode(chunk, first, last) {
  showCode(chunk, first, last);
  if (matchMedia("(max-width: 860px)").matches) $("code").scrollIntoView({ behavior: "smooth" });
}

// --- Answer -----------------------------------------------------------------

function renderWalk(chunk) {
  const links = (ids) =>
    ids.map((id) => {
      const c = retriever.byId.get(id);
      return el("button", { type: "button", className: "link", onclick: () => { renderWalk(c); openCode(c); } }, c.qualname);
    });
  const row = (label, ids, none) =>
    el("div", {}, el("span", {}, ids.length ? label : none), ...links(ids));
  $("walk").replaceChildren(
    el("h2", {}, el("code", {}, chunk.qualname)),
    el("p", { className: "where" }, `${chunk.path}, lines ${chunk.start} to ${chunk.end}`),
    el("p", {}, ...rich(chunk.doc ? rag.summary(chunk.doc) : "It has no docstring, so read the code itself.")),
    ...(chunk.kind === "function" || chunk.kind === "method"
      ? [el("div", { className: "flow" },
          row("Called by", chunk.callers, "No callers we could trace inside Flask"),
          el("div", { className: "self" }, chunk.signature),
          row("Calls", chunk.calls, "Calls nothing else we could trace inside Flask"))]
      : []),
    chunk.raises.length ? el("p", {}, "Can raise ", ...rich(chunk.raises.map((r) => `\`${r}\``).join(", ")), ".") : ""
  );
}

function renderHits(result) {
  $("hits").replaceChildren(
    ...result.hits.map(({ chunk }) =>
      el("li", {},
        el("button", { type: "button", className: "link", onclick: () => { renderWalk(chunk); openCode(chunk); } }, chunk.qualname),
        el("small", {}, ...rich(rag.summary(chunk.doc).split(/(?<=\.)\s/)[0] || chunk.path)))
    )
  );
  const cell = (n) => el("td", {}, n ? String(n) : "none");
  $("ranks").replaceChildren(
    el("tr", {}, ...["Match", "Name", "Keyword", "Meaning"].map((h) => el("th", {}, h))),
    ...result.hits.map((h) =>
      el("tr", {}, el("td", {}, el("code", {}, h.chunk.qualname)), cell(h.ranks.name), cell(h.ranks.keyword), cell(h.ranks.meaning)))
  );
  $("similarity").textContent = result.similarity === null
    ? "Meaning search was not available for this question."
    : `Closest match in meaning: ${result.similarity.toFixed(2)}. Below 0.62, the question is treated as not being about this code.`;
}

function renderClaude(text, sources, done) {
  const verdict = rag.check(text, sources);
  const body = text.split(/\n{2,}/).filter((p) => p.trim()).map((para) => {
    const p = el("p", { style: "white-space: pre-line" });
    let at = 0;
    const plain = (s) => p.append(...rich(s.replace(/^#+\s*/gm, "")));
    for (const m of para.matchAll(rag.CITE)) {
      plain(para.slice(at, m.index));
      const src = sources[m[1] - 1], bad = verdict.badCitations.includes(m[0]);
      const label = src ? `${src.name}${m[2] ? `:${m[2]}${m[3] ? `-${m[3]}` : ""}` : ""}` : m[0];
      p.append(el("button", {
        type: "button", className: bad ? "cite bad" : "cite", disabled: bad,
        onclick: () => openCode(src, Number(m[2]) || undefined, Number(m[3] || m[2]) || undefined),
      }, label));
      at = m.index + m[0].length;
    }
    plain(para.slice(at));
    return p;
  });
  const problems = [];
  if (!verdict.citations) problems.push("it cites no lines");
  if (verdict.badCitations.length) problems.push(`citations pointing outside the sources: ${verdict.badCitations.length}`);
  if (verdict.unknownNames.length) problems.push(`these names are not in the sources: ${verdict.unknownNames.join(", ")}`);
  $("claude").replaceChildren(
    el("h2", {}, "Claude’s explanation"),
    ...body,
    done
      ? el("p", { className: problems.length ? "verdict bad" : "verdict" },
          problems.length
            ? `Check this answer against the code: ${problems.join("; ")}.`
            : `All ${verdict.citations} citations point to lines Claude was given. That shows where to look, not that every sentence is right.`)
      : el("p", { className: "verdict" }, "Writing…")
  );
}

async function askClaude(question, sources, key, mine) {
  renderClaude("", sources, false);
  try {
    const { default: Anthropic } = await import("./anthropic.js");
    // Safe here only because each visitor uses their own key, in their own tab.
    const client = new Anthropic({ apiKey: key, dangerouslyAllowBrowser: true });
    const stream = client.beta.messages.stream({
      model: rag.CLAUDE_MODEL,
      max_tokens: 16000,
      output_config: { effort: "medium" },
      system: rag.SYSTEM,
      messages: [{ role: "user", content: rag.buildPrompt(question, sources) }],
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
    });
    let text = "";
    stream.on("text", (delta) => {
      if (mine !== run) return stream.abort();
      text += delta;
      renderClaude(text, sources, false);
    });
    const message = await stream.finalMessage();
    if (mine !== run) return;
    if (message.stop_reason === "refusal") throw new Error("Claude declined to answer this question.");
    if (message.stop_reason === "max_tokens") text += "\n\n(The answer was cut off at the length limit.)";
    renderClaude(text, sources, true);
  } catch (err) {
    if (mine !== run) return;
    const reason = err.status === 401 ? "Anthropic did not accept that API key. Check it and ask again."
      : err.status === 429 ? "Your Anthropic account is at its rate limit. Wait a minute and ask again."
      : `Claude could not answer: ${err.message}`;
    $("claude").replaceChildren(el("p", { className: "verdict bad" }, reason));
  }
}

// --- Asking -----------------------------------------------------------------

async function embed(question) {
  if (examples[question]) return Float32Array.from(examples[question], (x) => x / 127);
  embedder ??= (async () => {
    const { pipeline } = await import(TRANSFORMERS);
    return pipeline("feature-extraction", rag.MODEL, {
      dtype: "q8",
      progress_callback: (p) => {
        if (p.status === "progress" && p.file.endsWith(".onnx") && p.total)
          status(`Downloading the search model, once only: ${Math.round((100 * p.loaded) / p.total)}% of ${Math.round(p.total / 1e6)} MB`);
      },
    });
  })();
  try {
    const out = await (await embedder)(rag.QUERY_PREFIX + question, { pooling: "cls", normalize: true });
    return out.data;
  } catch (err) {
    console.error(err);
    embedder = undefined; // try again on the next question
    return null;
  }
}

async function ask(question) {
  question = question.trim();
  if (!question || !retriever) return;
  const mine = ++run;
  $("q").value = question;
  history.replaceState(null, "", `?q=${encodeURIComponent(question)}`);
  status(examples[question] || embedder ? "Searching…" : "Loading the search model…");
  const vector = await embed(question);
  if (mine !== run) return; // a newer question replaced this one

  const result = retriever.search(question, vector);
  $("claude").replaceChildren();
  if (!result.hits.length) {
    $("out").hidden = true;
    return status("Nothing in Flask matches that. Try naming a function, such as “explain url_for”.");
  }
  status(vector ? "" : "The search model could not load, so this used keywords and names only. Results may be weaker.");
  $("notice").hidden = result.answerable;
  $("notice").textContent = result.unknown.length
    ? `Flask has no code named ${result.unknown.join(", ")}. The closest matches are below.`
    : "This doesn’t look like a question about Flask’s code. The closest matches are below, but they may not help.";
  renderWalk(result.hits[0].chunk);
  renderHits(result);
  showCode(result.hits[0].chunk);
  $("out").hidden = false;

  const key = $("key").value.trim();
  if (key && result.answerable) {
    const sources = [...result.hits.map((h) => h.chunk), ...retriever.neighbours(result)];
    await askClaude(question, sources, key, mine);
  }
}

async function start() {
  status("Loading the code index…");
  try {
    const get = async (file) => {
      const res = await fetch(`index/${file}`);
      if (!res.ok) throw new Error(`${file}: ${res.status}`);
      return res;
    };
    const [data, vectors, ex] = await Promise.all([
      get("chunks.json").then((r) => r.json()),
      get("vectors.i8").then((r) => r.arrayBuffer()),
      get("examples.json").then((r) => r.json()),
    ]);
    meta = data.meta;
    examples = ex;
    retriever = new rag.Retriever(data.chunks, new Int8Array(vectors));
  } catch (err) {
    return status(`The code index did not load (${err.message}). Reload the page. If you opened the file directly, run a local server instead: see the README.`);
  }
  status("");
  $("examples").replaceChildren(
    ...Object.keys(examples).map((q) => el("button", { type: "button", onclick: () => ask(q) }, q)));
  const q = new URLSearchParams(location.search).get("q");
  if (q) ask(q);
}

$("ask").addEventListener("submit", (e) => { e.preventDefault(); ask($("q").value); });
start();
