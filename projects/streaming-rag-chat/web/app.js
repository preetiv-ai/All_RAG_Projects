import { render } from "./markdown.js";
import { demoStream, Retriever } from "./rag.js";
import { readEvents } from "./sse.js";

const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "Why use SSE instead of WebSockets?",
  "How does the stop button work?",
  "What is time to first token?",
  "Who won the 2023 Rugby World Cup?",
];

let history = [];
let controller = null; // set while an answer is arriving
let browserRetriever = null; // set when there is no server
let shown = null; // the answer whose passages are in the side panel

// ---------- Where answers come from ----------

async function connect() {
  try {
    const response = await fetch("api/health");
    if (!response.ok) throw new Error("no server");
    const health = await response.json();
    $("mode").textContent = health.mode === "claude"
      ? `Answers written by ${health.model}`
      : "Demo mode: answers quote the notes. Add an API key for written answers.";
  } catch {
    const response = await fetch("corpus.json");
    browserRetriever = new Retriever(await response.json());
    $("mode").textContent = "Browser demo: answers quote the notes, and nothing is sent to a server.";
  }
}
const ready = connect();
ready.catch(() => { $("mode").textContent = "Couldn't load the notes. Reload the page to try again."; });

async function openStream(payload, signal) {
  await ready;
  if (browserRetriever) return demoStream(browserRetriever, payload, signal);
  const response = await fetch("api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw new Error(`The server returned an error (${response.status}).`);
  return response.body;
}

// ---------- Asking ----------

async function ask(question) {
  if (controller) return;
  const mine = (controller = new AbortController());
  const started = performance.now();
  const live = $("live").checked;
  const answer = { text: "", sources: [], element: null, error: "", complete: false };
  let firstAt = 0;
  let tokens = 0;
  let frame = 0;

  $("intro").hidden = true;
  $("clear").hidden = false;
  add("div", "question", question);
  answer.element = add("div", "answer");
  answer.element.addEventListener("click", (event) => {
    const cite = event.target.closest(".cite");
    if (cite) openSource(answer, Number(cite.dataset.n));
  });
  answer.element.innerHTML = '<p class="waiting">Looking for passages…</p>';
  setBusy(true);
  resetPanel();
  scrollDown();

  const paint = () => {
    frame = 0;
    if (!answer.text) return;
    const follow = nearBottom();
    answer.element.innerHTML = render(answer.text, answer.sources.length);
    if (follow) scrollDown();
  };

  try {
    const body = await openStream({ question, history }, mine.signal);
    for await (const { type, data, raw } of readEvents(body)) {
      logEvent(raw);
      if (type === "sources") {
        answer.sources = data.sources;
        showSources(answer);
        step("sources", started);
        answer.element.innerHTML = `<p class="waiting">${data.sources.length ? "Reading the passages…" : "No matching passages…"}</p>`;
      } else if (type === "token") {
        if (!firstAt) {
          firstAt = performance.now();
          step("first", started);
          if (live) answer.element.classList.add("writing");
        }
        answer.text += data.text;
        if (live) frame ||= requestAnimationFrame(paint); // at most one repaint per frame
      } else if (type === "done") {
        answer.complete = true;
        tokens = data.output_tokens;
        if (data.stop_reason === "max_tokens") answer.error = "The answer reached its length limit.";
      } else if (type === "error") {
        answer.error = data.message;
      }
    }
    if (!answer.complete && !answer.error) answer.error = "The connection closed before the answer finished.";
  } catch (error) {
    if (!mine.signal.aborted) {
      answer.error = error instanceof TypeError ? "Couldn't reach the server. Check that it is running." : error.message;
    }
  }

  if (controller !== mine) return; // the chat was cleared while this ran
  cancelAnimationFrame(frame);
  paint();
  answer.element.classList.remove("writing");
  if (!answer.text) answer.element.innerHTML = "";
  if (mine.signal.aborted) notice(answer.element, "You stopped this answer.");
  if (answer.error) notice(answer.element, answer.error, () => ask(question));
  if (answer.complete) {
    step("done", started);
    const seconds = (performance.now() - firstAt) / 1000;
    if (firstAt && seconds > 0.05) set("rate", `${Math.round(tokens / seconds)} ${browserRetriever || $("mode").textContent.startsWith("Demo") ? "words" : "tokens"}/s`);
    // Only finished answers go back to the model as history.
    history.push({ role: "user", content: question }, { role: "assistant", content: answer.text });
    history = history.slice(-40);
  }
  $("status").textContent = answer.error || (mine.signal.aborted ? "Answer stopped" : "Answer finished");
  controller = null;
  setBusy(false);
  if (nearBottom()) scrollDown();
}

// ---------- Page updates ----------

function add(tag, className, text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  $("log").append(element);
  return element;
}

function notice(parent, text, retry) {
  const p = document.createElement("p");
  p.className = retry ? "notice bad" : "notice";
  p.textContent = text;
  if (retry) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Try again";
    button.onclick = () => { if (!controller) { button.remove(); retry(); } };
    p.append(button);
  }
  parent.append(p);
}

function setBusy(busy) {
  const hadFocus = [$("send"), $("stop"), $("question")].includes(document.activeElement);
  $("send").hidden = busy;
  $("stop").hidden = !busy;
  if (hadFocus) $("question").focus();
}

const wide = matchMedia("(min-width: 861px)");
const scroller = () => (wide.matches ? $("log") : document.scrollingElement);
function nearBottom() {
  if (!wide.matches) return $("form").getBoundingClientRect().top > $("log").getBoundingClientRect().bottom - 90;
  const s = scroller();
  return s.scrollHeight - s.scrollTop - s.clientHeight < 90;
}
function scrollDown() {
  if (wide.matches) $("log").scrollTop = $("log").scrollHeight;
  else $("form").previousElementSibling.lastElementChild.scrollIntoView({ block: "end" });
}

function set(name, value) {
  const li = document.querySelector(`[data-step="${name}"]`);
  li.classList.toggle("reached", value !== "–");
  li.lastElementChild.textContent = value;
}
const step = (name, started) => set(name, `${((performance.now() - started) / 1000).toFixed(2)} s`);

let events = 0;
function logEvent(raw) {
  $("count").textContent = `(${++events})`;
  $("raw").append(`${raw}\n\n`);
  $("raw").scrollTop = $("raw").scrollHeight;
}
function resetPanel() {
  for (const name of ["sources", "first", "done", "rate"]) set(name, "–");
  $("raw").textContent = "";
  $("count").textContent = "";
  events = 0;
}

function showSources(answer) {
  shown = answer;
  $("sources").replaceChildren(...answer.sources.map((source) => {
    const details = document.createElement("details");
    details.className = "source";
    const summary = document.createElement("summary");
    summary.textContent = `${source.n}. ${source.section || source.title}`;
    const text = document.createElement("p");
    text.textContent = `${source.text}\n\nFrom “${source.title}”, match score ${source.score}`;
    details.append(summary, text);
    return details;
  }));
  if (!answer.sources.length) {
    $("sources").innerHTML = '<p class="empty">No passage matched this question.</p>';
  }
}

function openSource(answer, n) {
  if (shown !== answer) showSources(answer);
  [...$("sources").children].forEach((element, i) => {
    element.open = i === n - 1;
    element.classList.toggle("found", i === n - 1);
  });
  const target = $("sources").children[n - 1];
  target.scrollIntoView({ block: "nearest" });
  target.firstElementChild.focus({ preventScroll: true });
}

// ---------- Controls ----------

const box = $("question");
const resize = () => { box.style.height = "auto"; box.style.height = `${box.scrollHeight + 2}px`; };
box.addEventListener("input", resize);
box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = box.value.trim();
  if (!question || controller) return;
  box.value = "";
  resize();
  ask(question);
});
$("stop").addEventListener("click", () => controller?.abort());
$("clear").addEventListener("click", () => {
  controller?.abort();
  controller = null;
  history = [];
  shown = null;
  $("log").querySelectorAll(".question, .answer").forEach((e) => e.remove());
  $("intro").hidden = false;
  $("clear").hidden = true;
  $("sources").innerHTML = '<p class="empty">The passages used for an answer appear here.</p>';
  resetPanel();
  setBusy(false);
  box.focus();
});
for (const text of EXAMPLES) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.onclick = () => ask(text);
  $("examples").append(button);
}
