// Personal second brain: finds the passage in your notes that answers a question.
import { readFileSync } from 'node:fs';
import { fileBytes, project, required, transformers, UserError } from '../../hub/sdk.mjs';
import * as brain from '../../projects/personal-second-brain/web/brain.js';
import { SAMPLES } from '../../projects/personal-second-brain/web/samples.js';

const at = (...parts) => project('personal-second-brain', ...parts);

async function pages(bytes) {
  const pdf = await import('pdfjs-dist/legacy/build/pdf.mjs');
  const doc = await pdf.getDocument({ data: new Uint8Array(bytes), verbosity: 0 }).promise, out = [];
  for (let n = 1; n <= doc.numPages; n++) {
    const { items } = await (await doc.getPage(n)).getTextContent();
    out.push(items.map((x) => x.str + (x.hasEOL ? '\n' : '')).join(''));
  }
  return out;
}
async function read(name, bytes) {
  if (!/\.(pdf|md|markdown|txt)$/i.test(name)) throw new UserError('Choose a .pdf, .md or .txt file.');
  const chunks = /\.pdf$/i.test(name) ? brain.chunkPages(name, await pages(bytes)) : brain.chunkText(name, bytes.toString('utf8'));
  if (!chunks.length) throw new UserError('There is no text in that file. If it is a scan, it needs text recognition (OCR) first.');
  return chunks;
}

let embed;
async function fill(chunks) {
  const store = new brain.Brain();
  store.add(chunks);
  if (embed) for (const c of chunks) c.vector = await embed(brain.embedText(c));
  return store;
}
let samples, own = { key: null, store: null };

export async function run(inputs, ctx) {
  const question = required(inputs, 'question', 'Type a question first.');
  if (!embed) {
    ctx.status('Loading the search model. The first time, this downloads 34 MB');
    try {
      const { pipeline } = await transformers();
      const pipe = await pipeline('feature-extraction', 'Xenova/bge-small-en-v1.5', { dtype: 'q8' });
      embed = async (text) => Array.from((await pipe(text, { pooling: 'cls', normalize: true })).data);
    } catch (e) { console.error(e); }
  }
  const file = fileBytes(inputs.file);
  let store;
  if (file) {
    const key = `${file.name}:${file.bytes.length}:${inputs.file.data.slice(-64)}`;
    if (own.key !== key) { ctx.status(`Reading ${file.name}`); own = { key, store: await fill(await read(file.name, file.bytes)) }; }
    store = own.store;
  } else {
    if (!samples) { ctx.status('Reading the sample notes'); samples = await fill((await Promise.all(SAMPLES.map((p) => read(p, readFileSync(at('sample_notes', p)))))).flat()); }
    store = samples;
  }
  const vector = embed ? await embed(brain.QUERY_PREFIX + question) : null;
  const { hits } = store.search(question, vector);
  if (!hits.length) return [{ type: 'answer', tone: 'warn', text: 'I could not find this in your notes.' }];
  const quotes = [];
  for (const c of hits) quotes.push(await brain.bestSentence(question, c, embed, vector));
  const blocks = [];
  if (ctx.writer === 'local') {
    ctx.status('The local model is writing');
    const system = readFileSync(at('kb/ask.py'), 'utf8').match(/SYSTEM = f"""([\s\S]*?)"""/)[1].replaceAll('\\\n', '').replace('{NOT_FOUND}', 'I could not find this in your notes.');
    blocks.push({ type: 'answer', label: 'Written answer', text: await ctx.localChat(system, `Passages:\n\n${hits.map((c, i) => `[${i + 1}] ${c.path} › ${c.locator}\n${c.text}`).join('\n\n')}\n\nQuestion: ${question}`, 400) });
  }
  blocks.push({ type: 'answer', label: `${hits[0].path}, ${hits[0].locator.replace('§ ', '')}`, text: quotes[0] });
  blocks.push({ type: 'sources', title: 'Closest passages', items: hits.map((c, i) => ({ title: c.path, meta: c.locator.replace('§ ', ''), text: c.text, highlight: quotes[i] })) });
  if (!embed) blocks.push({ type: 'note', tone: 'warn', text: 'The search model did not load, so this used keywords only.' });
  blocks.push({ type: 'note', text: 'It always shows the closest passage, even when your notes do not hold the answer.' });
  return blocks;
}
