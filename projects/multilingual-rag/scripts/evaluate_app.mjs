// Runs the page's own search code in Node over data/questions.json.
//   node scripts/evaluate_app.mjs [--verbose]
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { ort, Tokenizer } from '../vendor/runtime.js';
import { Index, makeEmbedder, detectLang, fold } from '../rag.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const json = p => JSON.parse(readFileSync(root + p, 'utf8'));
const manifest = json('model/manifest.json');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmBinary = readFileSync(root + 'vendor/ort-wasm-simd-threaded.wasm');
ort.env.wasm.wasmPaths = root + 'vendor/';
const session = await ort.InferenceSession.create(new Uint8Array(Buffer.concat(manifest.parts.map(p => readFileSync(root + 'model/' + p)))));
const embedder = makeEmbedder(ort, new Tokenizer(json('model/tokenizer.json'), json('model/tokenizer_config.json')), session);
const vec = readFileSync(root + 'data/vectors.bin');
const i8 = b => new Int8Array(b.buffer, b.byteOffset, b.length);
const index = new Index(json('data/corpus.json'), i8(vec), json('data/sentences.json'), i8(readFileSync(root + 'data/sentence_vectors.bin')));

const { items } = json('data/questions.json');
const report = {};
for (const lang of ['en', 'mi']) {
  const r = report[lang] = { questions: items.length, language_ok: 0, top1: 0, top6: 0, quote: 0 };
  for (const it of items) {
    const q = it[lang], v = await embedder.query(q), ql = detectLang(q);
    const hits = index.search(q, v, { k: 6, qlang: ql });
    const rank = hits.findIndex(h => it.titles.includes(h.doc.title));
    const quotes = [];
    for (const l of ['en', 'mi']) quotes.push(index.quote(q, v, index.search(q, v, { langs: [l], k: 2, qlang: ql })));
    const ok = quotes.some(s => it.answer.some(a => fold(s.text).includes(fold(a))));
    r.language_ok += ql === lang; r.top1 += rank === 0; r.top6 += rank >= 0; r.quote += ok;
    if (process.argv.includes('--verbose')) console.log(`${ql === lang ? ' ' : 'L'} rank ${rank + 1 || '-'} ${ok ? 'quote' : '     '} | ${q} | ${hits.slice(0, 2).map(h => h.doc.title).join(', ')}\n      ${quotes.map(s => s.score.toFixed(3) + ' ' + s.text.slice(0, 130)).join('\n      ')}`);
  }
}
console.table(report);
writeFileSync(root + 'data/app_check.json', JSON.stringify(report, null, 1));
