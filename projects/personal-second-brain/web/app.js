import * as brain from "./brain.js";
import { EXAMPLES, SAMPLES } from "./samples.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL = "Xenova/bge-small-en-v1.5";
const $ = (id) => document.getElementById(id);
const el = (tag, text = "", cls = "") => Object.assign(document.createElement(tag), { textContent: text, className: cls });
const say = (text) => ($("status").textContent = text);

let asked = 0; // a newer question makes an older one stop drawing

function startAnswer() {
  $("out").hidden = false;
  $("answer").replaceChildren();
  $("hits").replaceChildren();
  $("notice").hidden = $("warnings").hidden = true;
  $("sources").hidden = false;
  $("sources-title").textContent = "Passages";
  return ++asked;
}

function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = false;
}

function hit(n, path, locator, text, quote = "") {
  const li = el("li");
  li.id = `s${n}`;
  li.append(el("h3", path), el("p", locator, "where"));
  const body = el("p", "", "passage"), at = quote ? text.indexOf(quote) : -1;
  if (at < 0) body.textContent = text;
  else body.append(text.slice(0, at), el("mark", quote), text.slice(at + quote.length));
  li.append(body);
  return li;
}

// ---- On your computer: the Python server searches and a local model writes the answer ----

function localMode(info) {
  $("intro").textContent = `Searching ${info.files.toLocaleString()} files. Everything runs on this computer.`;
  if (!info.files) say("No files yet. Run: python -m kb index");
  else if (!info.ollama) say("Ollama is not running, so you get matching passages without a written answer.");
  else if (info.missing_models.length) say(`Model missing. Run: ollama pull ${info.missing_models[0]}`);
  else if (info.waiting) say(`${info.waiting.toLocaleString()} passages are only searchable by keyword. Run: python -m kb embed`);

  return async (question) => {
    const me = startAnswer();
    say("Searching…");
    const r = await fetch("api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    if (!r.ok) throw new Error(`The server answered ${r.status}.`);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", answer = "", sources = [], finished = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (me !== asked) return reader.cancel();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const e of lines.map((l) => JSON.parse(l))) {
        if (e.type === "sources") {
          sources = e.sources;
          $("hits").replaceChildren(...sources.map((s) => hit(s.n, s.path, s.locator, s.text)));
          say("Reading the passages and writing…");
        } else if (e.type === "notice") notice(e.text);
        else if (e.type === "text") drawAnswer((answer += e.text), sources);
        else if (e.type === "done") {
          finished = true;
          showCited(e);
        }
      }
    }
    if (!finished) throw new Error("The answer stopped early.");
    say("");
  };
}

function drawAnswer(answer, sources) {
  const p = el("p");
  for (const part of answer.split(/(\[\d+(?:\s*,\s*\d+)*\])/)) {
    if (!/^\[\d/.test(part)) p.append(part);
    else for (const n of part.match(/\d+/g)) {
      const s = sources[n - 1];
      if (!s) continue;
      const a = el("a", n, "cite");
      a.href = `#s${n}`;
      a.title = `${s.path} › ${s.locator}`;
      a.setAttribute("aria-label", `Source ${n}: ${a.title}`);
      p.append(a);
    }
  }
  $("answer").replaceChildren(p);
}

function showCited({ answered, cited, warnings }) {
  if (answered && cited.length) $("sources-title").textContent = "Passages, with the ones used marked";
  if (!answered) $("sources-title").textContent = "Closest passages";
  $("sources").hidden = !$("hits").children.length;
  for (const n of cited) $(`s${n}`).classList.add("used");
  $("warnings").replaceChildren(...warnings.map((w) => el("li", w)));
  $("warnings").hidden = !warnings.length;
}

// ---- In the browser only: reads files in this tab and shows the closest passage ----

async function browserMode() {
  const store = new brain.Brain();
  let embed = null, files = [], queue = Promise.resolve();

  async function read(path, file) {
    if (!/\.pdf$/i.test(path)) return brain.chunkText(path, await file.text());
    const pdf = await import("./vendor/pdf.min.mjs");
    pdf.GlobalWorkerOptions.workerSrc = new URL("./vendor/pdf.worker.min.mjs", import.meta.url).href;
    const task = pdf.getDocument({ data: new Uint8Array(await file.arrayBuffer()), verbosity: 0 });
    try {
      const doc = await task.promise, pages = [];
      for (let i = 1; i <= doc.numPages; i++) {
        const { items } = await (await doc.getPage(i)).getTextContent();
        pages.push(items.map((t) => t.str + (t.hasEOL ? "\n" : "")).join(""));
      }
      return brain.chunkPages(path, pages);
    } finally {
      await task.destroy();
    }
  }

  function draw() {
    $("count").textContent = files.length === 1 ? "1 file" : `${files.length} files`;
    $("filelist").replaceChildren(...files.map((f) => el("li", f)));
    $("clear").hidden = !files.some((f) => SAMPLES.includes(f));
  }

  function problem(text) {
    $("problems").append(el("li", text));
    $("problems").hidden = false;
  }

  async function add(path, file) {
    try {
      const chunks = await read(path, file);
      if (!chunks.length) return problem(`${path} has no text to search. It may be a scan.`);
      store.remove(path);
      store.add(chunks);
      if (!files.includes(path)) files.push(path);
    } catch (e) {
      problem(`${path} could not be read: ${e.message}`);
    }
  }

  async function makeVectors() {
    if (!embed) return;
    const todo = store.chunks.filter((c) => !c.vector);
    for (const [i, c] of todo.entries()) {
      if (i % 5 === 0) {
        say(`Learning what the files mean, ${i} of ${todo.length} passages`);
        await new Promise((r) => setTimeout(r)); // lets the page respond
      }
      c.vector = await embed(brain.embedText(c));
    }
    say("");
  }

  $("library").hidden = false;
  await Promise.all(SAMPLES.map(async (path) => {
    const r = await fetch(`sample_notes/${path}`);
    if (r.ok) await add(path, await r.blob());
    else problem(`${path} did not load`);
  }));
  draw();

  const take = (list) => {
    const picked = [...list];
    $("problems").replaceChildren();
    $("problems").hidden = true;
    queue = queue.then(async () => {
      for (const f of picked) {
        say(`Reading ${f.name}`);
        if (/\.(md|markdown|txt|pdf)$/i.test(f.name)) await add(f.webkitRelativePath || f.name, f);
        else problem(`${f.name} is not a type this page reads. Use .md, .txt or .pdf.`);
        draw();
      }
      say("");
      await makeVectors();
    });
  };
  $("files").onchange = (e) => {
    take(e.target.files);
    e.target.value = "";
  };
  addEventListener("dragover", (e) => {
    e.preventDefault();
    $("drop").classList.add("over");
  });
  addEventListener("dragleave", (e) => e.relatedTarget || $("drop").classList.remove("over"));
  addEventListener("drop", (e) => {
    e.preventDefault();
    $("drop").classList.remove("over");
    take(e.dataTransfer.files);
  });
  $("clear").onclick = () => {
    SAMPLES.forEach((s) => store.remove(s));
    files = files.filter((f) => !SAMPLES.includes(f));
    $("examples").hidden = true;
    draw();
  };

  queue = queue.then(async () => {
    say("Loading the search model, 34 MB the first time. Keyword search works already.");
    try {
      const { pipeline } = await import(TRANSFORMERS);
      const run = await pipeline("feature-extraction", MODEL, { dtype: "q8" });
      embed = async (text) => (await run(text, { pooling: "cls", normalize: true })).data.slice();
      await makeVectors();
    } catch (e) {
      console.error(e);
      say("The search model did not load, so this page is matching keywords only.");
    }
  });

  return async (question) => {
    const me = startAnswer();
    const vector = embed ? await embed(brain.QUERY_PREFIX + question) : null;
    const { hits } = store.search(question, vector);
    if (!hits.length) {
      notice(files.length ? "I could not find this in your notes." : "Add some files first.");
      $("sources").hidden = true;
      return;
    }
    const quotes = [];
    for (const c of hits) quotes.push(await brain.bestSentence(question, c, embed, vector));
    if (me !== asked) return;
    const [first, ...others] = hits.map((c, i) => hit(i + 1, c.path, c.locator, c.text, quotes[i]));
    const best = el("div", "", "best");
    best.append(...first.childNodes);
    $("answer").replaceChildren(el("p", "The closest passage in your files:", "lead"), best);
    $("hits").replaceChildren(...others);
    $("sources-title").textContent = "Other passages";
    $("sources").hidden = !others.length;
  };
}

// ---- Start ----

async function localStatus() {
  if (!["localhost", "127.0.0.1"].includes(location.hostname)) return null;
  try {
    const r = await fetch("api/status");
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

const info = await localStatus();
const answer = info ? localMode(info) : await browserMode();

if (!info) {
  $("examples").append(...EXAMPLES.map((q) => {
    const b = Object.assign(el("button", q), { type: "button" });
    b.onclick = () => {
      $("q").value = q;
      $("ask").requestSubmit();
    };
    return b;
  }));
}
$("ask").onsubmit = async (e) => {
  e.preventDefault();
  const question = $("q").value.trim();
  if (!question) return;
  try {
    await answer(question);
  } catch (err) {
    say("");
    notice(`Something went wrong: ${err.message}`);
  }
};
document.body.dataset.ready = "yes";
