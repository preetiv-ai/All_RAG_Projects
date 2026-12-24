// Prints the browser engine's top 10 for every evaluation question. Called by test_parity.py.
const fs = require("fs"), path = require("path"), at = f => path.join(__dirname, "..", f);
const { GraphRetriever } = require(at("engine.js"));
const read = f => JSON.parse(fs.readFileSync(at(f), "utf8"));
const g = new GraphRetriever(read("data/chunks.json").chunks, read("data/graph.json"));
const out = {};
for (const q of read("eval/questions.json")) {
  const r = g.rank(q.question);
  out[q.id] = { ranked: r.ranked.slice(0, 10), bridges: r.bridges, plain: g.plain(q.question, 10) };
}
console.log(JSON.stringify(out));
