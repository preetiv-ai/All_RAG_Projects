// Multilingual RAG: ask in English or te reo Māori, search documents in both.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { project, readJSON, required, UserError } from '../../hub/sdk.mjs';
import { ort, Tokenizer } from '../../projects/multilingual-rag/vendor/runtime.js';
import { Index, buildPrompt, detectLang, makeEmbedder } from '../../projects/multilingual-rag/rag.js';

const at = (file) => project('multilingual-rag', file);
const NAME = { en: 'English', mi: 'te reo Māori' };
const manifest = readJSON(at('model/manifest.json'));
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmBinary = readFileSync(at('vendor/ort-wasm-simd-threaded.wasm'));
ort.env.wasm.wasmPaths = pathToFileURL(at('vendor/')).href;
const session = await ort.InferenceSession.create(new Uint8Array(Buffer.concat(manifest.parts.map((p) => readFileSync(at('model/' + p))))));
const embedder = makeEmbedder(ort, new Tokenizer(readJSON(at('model/tokenizer.json')), readJSON(at('model/tokenizer_config.json'))), session);
const bytes = (file) => { const b = readFileSync(at(file)); return new Int8Array(b.buffer, b.byteOffset, b.length); };
const index = new Index(readJSON(at('data/corpus.json')), bytes('data/vectors.bin'), readJSON(at('data/sentences.json')), bytes('data/sentence_vectors.bin'));

export async function run(inputs, ctx) {
  const question = required(inputs, 'question', 'Type a question first.');
  const langs = ['en', 'mi'].includes(inputs.documents) ? [inputs.documents] : ['en', 'mi'];
  const qlang = detectLang(question), vector = await embedder.query(question);
  const hits = index.search(question, vector, { langs, k: 6, qlang });
  // As on the project's page: the other language's sentence is shown only when it is nearly as good.
  let best = langs.map((lang) => index.quote(question, vector, index.search(question, vector, { langs: [lang], k: 2, qlang }))).filter(Boolean).sort((a, b) => b.score - a.score);
  best = best.filter((b) => b.score > best[0].score - 0.05);
  const blocks = [];
  if (ctx.writer !== 'none') {
    ctx.status('Writing the answer');
    const { system, user } = buildPrompt(question, hits, ['en', 'mi'].includes(inputs.answer) ? inputs.answer : qlang);
    let text;
    if (ctx.writer === 'claude') {
      const { answer } = await import('../../projects/multilingual-rag/claude.js');
      let sent = 0;
      try { text = await answer(ctx.claudeKey, { system, user }, (all) => { ctx.delta(all.slice(sent)); sent = all.length; }); } catch (e) { throw new UserError(e.message); }
    } else text = await ctx.localChat(system, user, 300);
    blocks.push({ type: 'answer', text });
  }
  const weak = best[0].score < 0.86;
  for (const b of best) blocks.push({ type: 'answer', label: `Quoted from ${b.doc.title} (${NAME[b.doc.lang]})`, text: b.text, tone: weak ? 'warn' : undefined });
  blocks.push({ type: 'note', tone: weak ? 'warn' : undefined, text: `Question read as ${NAME[qlang]}. ` + (weak ? 'This is a weak match, so the documents may not cover it.' : 'The sentence above is quoted as written.') });
  blocks.push({ type: 'sources', title: 'Passages', items: hits.map((h) => ({ title: h.doc.title, url: h.doc.url, meta: NAME[h.doc.lang], text: h.doc.text })) });
  return blocks;
}
