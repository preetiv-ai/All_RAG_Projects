// Search quality on LongMemEval (cleaned, "S" split): does the right past session come back?
//   node eval/longmemeval.mjs path/to/longmemeval_s_cleaned.json [shard] [shards] [per type]
import { readFile } from 'node:fs/promises';
import * as ort from 'onnxruntime-node'; // the same model file on a faster runtime; npm install onnxruntime-node
import { Tokenizer } from '../vendor/runtime.js';
import { makeEmbedder } from '../embed.js';
import { MemoryStore, splitSentences } from '../memory.js';

const [file, shard = 0, shards = 1, perType = 20] = process.argv.slice(2);
const read = async p => JSON.parse(await readFile(new URL(p, import.meta.url), 'utf8'));
const session = await ort.InferenceSession.create(new URL('../model/minilm-l6-q8.onnx', import.meta.url).pathname, { intraOpNumThreads: 1 });
const raw = makeEmbedder(ort, new Tokenizer(await read('../model/tokenizer.json'), await read('../model/tokenizer_config.json')), session);
const cache = new Map();
async function embed(texts) {
  const fresh = [...new Set(texts)].filter(t => !cache.has(t)).sort((a, b) => a.length - b.length);
  (await raw(fresh)).forEach((v, i) => cache.set(fresh[i], v));
  return texts.map(t => cache.get(t));
}

// Questions about what the user said. "Assistant" questions are out: this bot does not store its own replies.
const TYPES = ['single-session-user', 'multi-session', 'knowledge-update', 'temporal-reasoning', 'single-session-preference'];
const all = JSON.parse(await readFile(file, 'utf8')).filter(q => !q.question_id.endsWith('_abs'));
const picked = TYPES.flatMap(t => {
  const of = all.filter(q => q.question_type === t), n = Math.min(+perType, of.length);
  return Array.from({ length: n }, (_, i) => of[Math.floor(i * of.length / n)]); // evenly spaced, no choosing
}).filter((_, i) => i % shards === +shard);

const out = [];
for (const q of picked) {
  const row = { type: q.question_type };
  const messages = q.haystack_sessions.flatMap((s, i) => s.filter(t => t.role === 'user').map(t => [i, t.content]));
  for (const [cut, pieces] of [['message', messages], ['sentence', messages.flatMap(([i, t]) => splitSentences(t).map(s => [i, s]))]]) {
    const store = new MemoryStore(embed);
    const vecs = await embed(pieces.map(p => p[1]));
    store.items = pieces.map(([i, text], n) => ({ id: 'm' + n, text, session: i, vec: vecs[n] }));
    const { hits } = await store.rank(q.question, q.question_date.slice(0, 10).replaceAll('/', '-'));
    const [qv] = await embed([q.question]);
    const byMeaning = store.items.map(m => ({ m, score: m.vec.reduce((s, x, d) => s + x * qv[d], 0) })).sort((a, b) => b.score - a.score);
    for (const [how, list] of [['meaning', byMeaning], ['full', hits]]) {
      const top = [...new Set(list.map(h => q.haystack_session_ids[h.m.session]))].slice(0, 5);
      row[`${cut}/${how}`] = { any: q.answer_session_ids.some(id => top.includes(id)), all: q.answer_session_ids.every(id => top.includes(id)) };
    }
  }
  out.push(row);
}
console.log(JSON.stringify(out));
