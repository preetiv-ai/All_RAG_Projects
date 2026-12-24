import { checkAnswer, verdict } from "./detector.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";
const MODEL = "Xenova/nli-deberta-v3-xsmall";
const $ = (id) => document.getElementById(id);
const load = async (path) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
};

const [heads, examples, savedScores, results] = await Promise.all([
  load("hallucination_detector/weights.json"), load("web/examples.json"),
  load("web/example_scores.json"), load("benchmark/results.json"),
]);

const VERDICTS = {
  supported: "Supported by the passages",
  unsupported: "Not found in the passages",
  contradicted: "The passages say otherwise",
  no_claim: "No claim to check",
};
let checks = [];
let answer = "";
let selected = -1;

let model;
/** Download the model once, then return a function giving [contradiction, entailment, neutral]. */
function loadModel() {
  model ??= (async () => {
    const { AutoTokenizer, AutoModelForSequenceClassification } = await import(TRANSFORMERS);
    const progress_callback = (p) => {
      if (p.status === "progress" && p.file.endsWith(".onnx")) {
        $("status").textContent = `Downloading the 87 MB model, first time only: ${Math.round(p.progress)}%`;
      }
    };
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
    const network = await AutoModelForSequenceClassification.from_pretrained(MODEL, { dtype: "q8", device: "wasm", progress_callback });
    return async (evidence, claim) => {
      const inputs = await tokenizer(evidence, { text_pair: claim, truncation: true, max_length: 384 });
      const { logits } = await network(inputs);
      const values = Array.from(logits.data, Number);
      const top = Math.max(...values);
      const exps = values.map((v) => Math.exp(v - top));
      const total = exps.reduce((a, b) => a + b);
      return exps.map((e) => e / total);
    };
  })();
  model.catch(() => { model = undefined; }); // let the next click try again
  return model;
}

async function run(classify, head) {
  const passages = $("passages").value.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const text = $("answer").value;
  const found = await checkAnswer(text, passages, head, classify, (done, total) => {
    if (done) $("status").textContent = `Checked ${done} of ${total} sentences`;
  });
  answer = text;
  checks = found;
  $("threshold").value = head.threshold;
  selected = checks.findIndex((c) => verdict(c, head.threshold) !== "supported" && !c.noClaim);
  render();
}

function render() {
  const threshold = Number($("threshold").value);
  $("threshold-value").textContent = threshold.toFixed(2);
  const verdicts = checks.map((c) => verdict(c, threshold));
  const flagged = verdicts.filter((v) => v === "unsupported" || v === "contradicted").length;
  $("summary").textContent = flagged
    ? `${flagged} of ${checks.length} sentences flagged`
    : "Every sentence looks supported";

  const nodes = [];
  let position = 0;
  checks.forEach((check, i) => {
    nodes.push(answer.slice(position, check.start));
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = check.text;
    button.className = verdicts[i];
    button.setAttribute("aria-pressed", i === selected);
    button.setAttribute("aria-label", `${check.text} ${VERDICTS[verdicts[i]]}`);
    button.onclick = () => { selected = i; render(); $("marked").querySelectorAll("button")[i].focus(); };
    nodes.push(button);
    position = check.end;
  });
  nodes.push(answer.slice(position));
  $("marked").replaceChildren(...nodes);
  renderDetail(verdicts);
}

function renderDetail(verdicts) {
  const check = checks[selected];
  if (!check) {
    $("detail").replaceChildren(element("p", "Select a sentence to see the passage text it was compared with."));
    return;
  }
  const parts = [element("h3", `${VERDICTS[verdicts[selected]]} (score ${check.score.toFixed(2)})`)];
  if (check.missing.length) parts.push(element("p", `Words not in any passage: ${check.missing.join(", ")}`));
  parts.push(element("p", "Closest passage text:"));
  parts.push(...check.evidence.map((e) => element("blockquote", e.text)));
  $("detail").replaceChildren(...parts);
}

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

async function showExample(index) {
  const example = examples[index];
  $("passages").value = example.passages.join("\n\n");
  $("answer").value = example.answer;
  [...$("examples").children].forEach((b, i) => b.setAttribute("aria-pressed", i === index));
  const saved = [...savedScores[index]];
  await run(async () => saved.shift(), heads.full);
  $("status").textContent = "";
}

examples.forEach((example, i) => {
  const button = element("button", example.title);
  button.type = "button";
  button.onclick = () => showExample(i);
  $("examples").append(button);
});

$("form").onsubmit = async (event) => {
  event.preventDefault();
  $("check").disabled = true;
  [...$("examples").children].forEach((b) => b.setAttribute("aria-pressed", false));
  try {
    $("status").textContent = "Loading the model…";
    await run(await loadModel(), heads.full);
    $("status").textContent = "Checked in your browser. Nothing was sent to a server.";
  } catch (error) {
    console.error(error);
    await run(null, heads.lexical);
    $("status").textContent = "The model couldn't load here, so this used the word check only, which is less accurate.";
  }
  $("check").disabled = false;
};
$("threshold").oninput = render;

const percent = (x) => `${Math.round(x * 100)}%`;
const METHODS = [
  ["lettucedetect", "LettuceDetect base, a larger model trained on this dataset"],
  ["full", "This detector: word check plus AI model"],
  ["lexical", "Word check only"],
  ["nli", "AI model only"],
  ["flag_everything", "Flag every sentence"],
];
for (const [key, name] of METHODS) {
  const m = results[key]?.sentence;
  if (!m) continue;
  const row = document.createElement("tr");
  row.append(...[name, percent(m.precision), percent(m.recall), percent(m.f1)].map((t) => element("td", t)));
  if (key === "full") row.className = "chosen";
  $("results").append(row);
}
const { counts } = results;
$("results-intro").textContent =
  `Tested on ${counts.answers} AI-written answers from RAGTruth, where people marked ${counts.bad_sentences} of ` +
  `${counts.sentences.toLocaleString("en")} sentences as hallucinated. None of these answers were used to tune it.`;
$("results-note").textContent =
  "F1 combines the two columns before it into one score out of 100%. Treat a flag as a prompt to look, not as proof.";

await showExample(0);
