// node --test tests/test_multihop_browser.mjs
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import engine from "../engine.js";
import { Search, cleanPlan, multiHop } from "../multihop.js";

const root = fileURLToPath(new URL("..", import.meta.url));
const corpus = JSON.parse(readFileSync(`${root}data/multihop/corpus.json`, "utf8"));
const questions = JSON.parse(readFileSync(`${root}data/multihop/questions.json`, "utf8")).map((q) => q.question);

test("browser search returns the same passages as Python", () => {
  const script = "import json,sys\nfrom multihop.retriever import *\nr=Retriever(load_corpus(),'bm25')\n" +
    "print(json.dumps([[p.id for p in r.search(q,5)] for q in json.load(sys.stdin)]))";
  const out = execFileSync(process.env.PYTHON || "python3", ["-c", script], { cwd: root, input: JSON.stringify(questions) });
  const index = new Search(engine.BM25, corpus);
  assert.deepEqual(questions.map((q) => index.search(q, 5).map((p) => p.id)), JSON.parse(out));
});

test("the loop repairs a plan, carries answers forward and retries", async () => {
  const small = [
    { id: 0, title: "Night Harbour", text: "A 1961 film directed by Ana Brandt." },
    { id: 1, title: "Ana Brandt", text: "Ana Brandt was born in Lisbon." },
  ];
  const replies = [
    { steps: ["Who directed Night Harbour?", "Where was the director born?"] },
    { steps: ["Who directed Night Harbour?", "Where was #1 born?"] },
    { answer: "Ana Brandt", passage: 1 },
    { answer: "", passage: 0 },
    { answer: "Lisbon", passage: 1 },
  ];
  const run = await multiHop("Where was the director of Night Harbour born?", new Search(engine.BM25, small), async () => replies.shift(), { plan_examples: [] }, undefined, 1);
  assert.equal(run.answer, "Lisbon");
  assert.equal(run.hops[1].query, "Where was Ana Brandt born?");
  assert.ok(run.hops[1].retried);
});

test("a plan that points forward falls back to the question", () => {
  assert.deepEqual(cleanPlan(["Who?", "Where is #2?"], "q"), ["q"]);
});
