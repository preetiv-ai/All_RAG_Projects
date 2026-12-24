import { ort, Tokenizer } from './vendor/runtime.js';
import { Index, makeEmbedder, detectLang, words, buildPrompt } from './rag.js';

const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const NAME = { en: 'English', mi: 'te reo Māori' };
const state = { hits: [], question: '', qlang: 'en', run: 0 };

const EXAMPLES = {
  en: ['Which march did Whina Cooper lead in 1975?', 'Which stars are Matariki?', 'Who was the Māori Queen from 1966 to 2006?', 'Which two woods did Māori rub together to make fire?'],
  mi: ['Ko wai te tangata tuatahi i piki i a Maunga Everest?', 'Nōnahea i tīmata ai Te Wiki o te Reo Māori?', 'Ko ēhea rākau e rua hei hika i te ahi?', 'Ko tēhea maunga i arohaina e Tongariro?'],
};
for (const lang of ['en', 'mi']) for (const text of EXAMPLES[lang]) {
  const b = el('button', { type: 'button', textContent: text, disabled: true });
  b.onclick = () => { $('q').value = text; ask(); };
  $('ex-' + lang).append(el('li', {}, b));
}

async function get(url, type) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} returned ${r.status}`);
  return r[type]();
}
async function getModel(manifest) {
  let done = 0;
  const parts = await Promise.all(manifest.parts.map(async p => {
    const r = await fetch('model/' + p);
    if (!r.ok) throw new Error(`${p} returned ${r.status}`);
    const chunks = [];
    for (const reader = r.body.getReader(); ;) {
      const { done: end, value } = await reader.read();
      if (end) break;
      chunks.push(value); done += value.length;
      $('bar').value = done / manifest.bytes;
    }
    return chunks;
  }));
  const all = new Uint8Array(done);
  let at = 0;
  for (const c of parts.flat()) { all.set(c, at); at += c.length; }
  return all;
}

let index, embedder;
async function load() {
  const [docs, vecs, sents, svecs, tok, cfg, manifest] = await Promise.all([
    get('data/corpus.json', 'json'), get('data/vectors.bin', 'arrayBuffer'),
    get('data/sentences.json', 'json'), get('data/sentence_vectors.bin', 'arrayBuffer'),
    get('model/tokenizer.json', 'json'), get('model/tokenizer_config.json', 'json'), get('model/manifest.json', 'json')]);
  const n = l => docs.filter(d => d.lang === l).length;
  $('counts').textContent = `${n('mi')} Māori and ${n('en')} English passages`;
  $('status').textContent = `Loading the search model (${Math.round(manifest.bytes / 1e6)} MB, first visit only)…`;
  index = new Index(docs, new Int8Array(vecs), sents, new Int8Array(svecs));
  ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(await getModel(manifest), { executionProviders: ['wasm'] });
  embedder = makeEmbedder(ort, new Tokenizer(tok, cfg), session);
  $('bar').hidden = true;
  $('status').textContent = 'Ready';
  $('go').disabled = false;
  document.querySelectorAll('#examples button').forEach(b => b.disabled = false);
}

async function ask() {
  const question = $('q').value.trim();
  if (!question || !embedder) return;
  const run = ++state.run;
  $('status').textContent = 'Searching…';
  try {
    const t = performance.now();
    const qlang = detectLang(question);
    const pick = document.querySelector('[name=langs]:checked').value;
    const langs = pick === 'both' ? ['en', 'mi'] : [pick];
    const qvec = await embedder.query(question);
    const hits = index.search(question, qvec, { langs, k: 6, qlang });
    const best = [];
    for (const lang of langs) {
      const s = index.quote(question, qvec, index.search(question, qvec, { langs: [lang], k: 2, qlang }));
      if (s) best.push({ ...s, lang });
    }
    if (run !== state.run) return;
    Object.assign(state, { hits, question, qlang });
    best.sort((a, b) => b.score - a.score);
    // Show the other language's sentence only when it is nearly as good a match.
    show(best.filter(b => b.score > best[0].score - 0.05), best[0].score < 0.86);
    $('status').textContent = `Done in ${((performance.now() - t) / 1000).toFixed(1)} s`;
  } catch (e) {
    console.error(e);
    $('status').textContent = 'The search failed. Reload the page and try again.';
  }
}

function link(doc) { return el('a', { href: doc.url, textContent: doc.title, target: '_blank', rel: 'noopener', lang: doc.lang }); }
function show(best, weak) {
  $('out').hidden = false;
  $('heard').textContent = `Question read as ${NAME[state.qlang]}. ` + (weak
    ? 'Weak match: the documents may not cover this. Check the passages below.'
    : 'Closest match, quoted as written.');
  $('quotes').replaceChildren(...best.map(b => el('figure', { className: 'quote ' + b.lang },
    el('span', { className: 'tag', textContent: b.lang === 'mi' ? 'From a Māori document' : 'From an English document' }),
    el('blockquote', { textContent: b.text, lang: b.lang }),
    el('p', {}, link(b.doc)))));
  $('gen-out').textContent = '';
  const qw = new Set(words(state.question).filter(w => w.length > 3));
  $('hits').replaceChildren(...state.hits.map((h, i) => {
    const p = el('p', { lang: h.doc.lang });
    for (const part of h.doc.text.split(/([\p{L}\p{N}]+)/u)) p.append(qw.has(words(part)[0]) ? el('mark', { textContent: part }) : part);
    return el('li', { id: 'hit-' + (i + 1) },
      el('h3', {}, el('span', { textContent: i + 1 + '.' }), link(h.doc), el('span', { className: 'tag ' + h.doc.lang, textContent: NAME[h.doc.lang] })),
      p, el('p', { className: 'why', textContent: `Meaning match ${h.dense.toFixed(2)}, word match ${h.keyword.toFixed(1)}` }));
  }));
}

async function generate() {
  const key = $('key').value.trim(), out = $('gen-out');
  if (!key) { out.textContent = 'Enter an API key first.'; $('key').focus(); return; }
  if (!state.hits.length) return;
  $('gen').disabled = true; out.textContent = 'Writing…';
  const { question, hits, qlang, run } = state;
  const lang = $('alang').value === 'auto' ? qlang : $('alang').value;
  try {
    const { answer } = await import('./claude.js');
    const text = await answer(key, buildPrompt(question, hits, lang), t => { if (run === state.run) out.textContent = t; });
    if (run !== state.run) return;
    out.lang = lang;
    out.replaceChildren(...text.split(/(\[\d+\])/).map(p => {
      const m = p.match(/^\[(\d+)\]$/);
      return m && hits[m[1] - 1] ? el('a', { href: '#hit-' + m[1], textContent: p }) : p;
    }));
  } catch (e) { if (run === state.run) out.textContent = e.message; }
  finally { $('gen').disabled = false; }
}

async function results() {
  const r = await get('data/results.json', 'json');
  $('res-intro').textContent = r.intro;
  $('res-note').textContent = r.note;
  $('res').replaceChildren(
    el('thead', {}, el('tr', {}, ...r.columns.map(c => el('th', { textContent: c, scope: 'col' })))),
    el('tbody', {}, ...r.rows.map(row => el('tr', { className: row.ours ? 'ours' : '' },
      el('th', { textContent: row.name, scope: 'row' }), ...row.values.map(v => el('td', { textContent: v === null ? '–' : Math.round(v * 100) + '%' }))))));
}

$('ask').addEventListener('submit', e => { e.preventDefault(); ask(); });
document.querySelectorAll('[name=langs]').forEach(r => r.addEventListener('change', () => { if (state.question) ask(); }));
$('gen').addEventListener('click', generate);
results().catch(console.error);
load().catch(e => { console.error(e); $('bar').hidden = true; $('status').textContent = location.protocol === 'file:' ? 'Open this page through a web server or GitHub Pages. It cannot load the model from a file.' : 'The search model did not load. Check your connection and reload.'; });
