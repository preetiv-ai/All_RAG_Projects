// Browser version of multihop/pipeline.py. The search is GraphRAG's BM25 from engine.js, passed in as a class.
// tests/test_multihop_browser.mjs checks that it finds the same passages as Python.

export class Search {
  constructor(BM25, passages) {
    this.passages = passages;
    this.bm25 = new BM25(passages.map((p) => ({ ...p, heading: "" })));
  }

  search(query, k = 5, exclude = new Set()) {
    return [...this.bm25.scores(query)].sort((a, b) => b[1] - a[1] || a[0] - b[0])
      .map(([i]) => this.passages[i]).filter((p) => !exclude.has(p.id)).slice(0, k);
  }
}

export const resolve = (step, answers) => step.replace(/#(\d+)/g, (_, n) => answers[n - 1]);

export function cleanPlan(steps, question) {
  steps = steps.map((s) => s.trim()).filter(Boolean);
  const bad = steps.some((s, i) => [...s.matchAll(/#(\d+)/g)].some((m) => +m[1] < 1 || +m[1] > i));
  return !steps.length || steps.length > 5 || bad ? [question] : steps;
}

// The key goes straight from this page to api.anthropic.com and is never stored.
export function claude(key, model) {
  return async (system, user, schema, turns = []) => {
    const response = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "content-type": "application/json", "x-api-key": key, "anthropic-version": "2026-10-21",
        "anthropic-beta": "server-side-fallback-2026-07-01", "anthropic-dangerous-direct-browser-access": "true",
      },
      body: JSON.stringify({
        model, max_tokens: 16000, system, fallbacks: "default",
        messages: [...turns.flatMap(([u, a]) => [{ role: "user", content: u }, { role: "assistant", content: a }]), { role: "user", content: user }],
        output_config: { effort: "low", format: { type: "json_schema", schema } },
      }),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error?.message || `Claude returned HTTP ${response.status}`);
    if (body.stop_reason !== "end_turn") throw new Error(`Claude stopped with ${body.stop_reason}`);
    return JSON.parse(body.content.filter((b) => b.type === "text").map((b) => b.text).join(""));
  };
}

async function read(ask, prompts, question, passages, facts) {
  if (!passages.length) return ["", null];
  const blocks = passages.map((p, i) => `[${i + 1}] ${p.title}\n${p.text}`).join("\n\n");
  const known = facts.length ? `Known facts:\n${facts.join("\n")}\n\n` : "";
  const out = await ask(prompts.read, `${blocks}\n\n${known}Question: ${question}`, prompts.read_schema);
  const answer = out.answer.trim(), hit = passages[out.passage - 1];
  return answer && hit ? [answer, hit.id] : ["", null];
}

async function makePlan(question, ask, prompts) {
  const turns = prompts.plan_examples.map(([q, steps]) => [`Question: ${q}`, JSON.stringify({ steps })]);
  const first = `Question: ${question}`;
  let { steps } = await ask(prompts.plan, first, prompts.plan_schema, turns);
  const used = new Set(steps.flatMap((s) => [...s.matchAll(/#(\d+)/g)].map((m) => +m[1])));
  const unused = steps.slice(0, -1).map((_, i) => i + 1).filter((n) => !used.has(n)).map((n) => `#${n}`).join(", ");
  if (unused) {
    turns.push([first, JSON.stringify({ steps })]);
    const fix = `No later lookup uses ${unused}. Rewrite the steps so that a later lookup contains ${unused}.`;
    ({ steps } = await ask(prompts.plan, fix, prompts.plan_schema, turns));
  }
  return cleanPlan(steps, question);
}

export async function multiHop(question, index, ask, prompts, onHop = () => {}, k = 5) {
  const steps = await makePlan(question, ask, prompts), answers = [], facts = [], hops = [];
  for (const step of steps) {
    const query = resolve(step, answers);
    let found = index.search(query, k);
    const hop = { step, query, retrieved: found.map((p) => p.id), retried: false };
    [hop.answer, hop.evidence] = await read(ask, prompts, query, found, facts);
    if (!hop.answer) {
      hop.retried = true;
      found = index.search(`${query} ${question}`, k, new Set(hop.retrieved));
      hop.retrieved.push(...found.map((p) => p.id));
      [hop.answer, hop.evidence] = await read(ask, prompts, query, found, facts);
    }
    hops.push(hop);
    onHop(hop, hops.length, steps.length);
    if (!hop.answer) return { question, answer: "", hops };
    answers.push(hop.answer);
    facts.push(`${query} ${hop.answer}`);
  }
  return { question, answer: answers.at(-1), hops };
}
