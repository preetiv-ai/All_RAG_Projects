import { ort, Tokenizer } from './vendor/runtime.js';
import { makeEmbedder } from './embed.js';
import { MemoryStore } from './memory.js';
import { basicTurn } from './reply.js';
import { addDays, localToday, longDate, shortDate } from './dates.js';

const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const KEY = 'long-term-memory-chatbot';

// What a new visitor sees: an invented person, two earlier sessions.
const EXAMPLE = [
  { ago: 90, messages: ["Hi, I'm Ari. I live in Napier.", "I'm training for my first half marathon.", 'My sister Moana is allergic to peanuts.'] },
  { ago: 30, messages: ['I moved to Wellington, the wind is wild.', 'I adopted a cat called Biscuit two days ago.'] },
];
const TRY = ['Where do I live?', 'Where did I live before?', 'When did I adopt Biscuit?', "What's my dog's name?", 'I moved to Nelson yesterday.'];

let store, claude, busy = false;
let state = { day: localToday(), session: 1, example: false, memories: [] };

function save() {
  state.memories = store.toJSON();
  try { localStorage.setItem(KEY, JSON.stringify(state)); }
  catch { $('wallnote').textContent = 'This browser would not save the memories, so they will be gone when you close the page.'; }
}
function read() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY));
    return s && Array.isArray(s.memories) ? s : null;
  } catch { return null; }
}

/* ---------- Loading the model ---------- */

async function getModel() {
  const r = await fetch('model/minilm-l6-q8.onnx');
  if (!r.ok) throw new Error(`The model file returned ${r.status}`);
  const all = new Uint8Array(22972370);
  let at = 0;
  for (const reader = r.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    all.set(value, at); at += value.length;
    $('bar').value = at / all.length;
  }
  if (at !== all.length) throw new Error('The model file is incomplete');
  return all;
}
const json = async p => { const r = await fetch(p); if (!r.ok) throw new Error(`${p} returned ${r.status}`); return r.json(); };

async function start() {
  const [model, tok, cfg] = await Promise.all([getModel(), json('model/tokenizer.json'), json('model/tokenizer_config.json')]);
  $('status').textContent = 'Starting the model…';
  ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
  ort.env.wasm.numThreads = 1;
  const embed = makeEmbedder(ort, new Tokenizer(tok, cfg), await ort.InferenceSession.create(model, { executionProviders: ['wasm'] }));

  const saved = read();
  if (saved) {
    // Closing the page ends a session. The clock never runs backwards after a jump ahead.
    state = { ...saved, session: saved.session + 1, day: saved.day > localToday() ? saved.day : localToday() };
    store = new MemoryStore(embed, saved.memories);
  } else {
    store = new MemoryStore(embed);
    for (const [i, s] of EXAMPLE.entries()) for (const m of s.messages) await basicTurn(store, m, { day: addDays(state.day, -s.ago), session: i + 1 });
    state.session = EXAMPLE.length + 1;
    state.example = true;
  }
  save();
  $('loading').hidden = true;
  $('message').disabled = $('send').disabled = false;
  openSession();
}

/* ---------- Sessions ---------- */

let history = []; // this session's messages for Claude; thrown away when the session ends

function openSession() {
  history = [];
  $('log').replaceChildren(el('p', { className: 'mark', textContent: `New session on ${longDate(state.day)}. This chat starts empty. Only the memories came along.` }));
  $('session').textContent = `Session ${state.session}, ${shortDate(state.day)}`;
  drawWall();
  drawTry();
}

$('next').onsubmit = e => {
  e.preventDefault();
  if (!store || busy) return;
  state.day = addDays(state.day, +$('jump').value);
  state.session++;
  // Rebuilt from the saved text, exactly as after closing the page.
  store = new MemoryStore(store.embed, JSON.parse(JSON.stringify(store)));
  save();
  openSession();
  $('message').focus();
};

/* ---------- The wall of memories ---------- */

function drawWall(lit = new Set()) {
  $('count').textContent = `${store.current.length} ${store.current.length === 1 ? 'memory' : 'memories'}`;
  $('wallnote').textContent = state.example
    ? 'These are examples about an invented person. Erase them to start with your own.'
    : store.items.length ? 'Saved in this browser only.' : 'Nothing yet. Tell the bot something about yourself.';
  $('clear').hidden = !store.items.length;
  $('notes').replaceChildren(...[...store.items].reverse().map(m => {
    const newer = store.items.find(x => x.id === m.replacedBy);
    const forget = el('button', { type: 'button', textContent: 'Forget' });
    forget.setAttribute('aria-label', `Forget: ${m.text}`);
    forget.onclick = () => { if (busy) return; store.forget(m.id); save(); drawWall(); };
    return el('li', { className: `${newer ? 'old' : ''} ${lit.has(m.id) ? 'lit' : ''}` },
      el('span', { className: 't', textContent: m.text }),
      el('small', { textContent: `Session ${m.session}, ${shortDate(m.day)}` }),
      ...(newer ? [el('small', { textContent: `Replaced on ${shortDate(newer.day)}` })] : []),
      forget);
  }));
  // Scroll the wall only, never the page.
  const first = $('notes').querySelector('.lit');
  if (first) $('wall').scrollTop = first.offsetTop - $('wall').offsetTop - 80;
}

let eraseArmed;
$('clear').onclick = () => {
  if (busy) return;
  if (!eraseArmed) {
    $('clear').textContent = 'Press again to erase all memories';
    eraseArmed = setTimeout(() => { eraseArmed = 0; $('clear').textContent = 'Erase everything'; }, 4000);
    return;
  }
  clearTimeout(eraseArmed); eraseArmed = 0;
  $('clear').textContent = 'Erase everything';
  store.items = [];
  Object.assign(state, { example: false, session: 1, day: localToday() });
  save();
  openSession();
};

/* ---------- Chatting ---------- */

function drawTry() {
  $('try').replaceChildren(...(state.example ? TRY : []).map(text => {
    const b = el('button', { type: 'button', textContent: text });
    b.onclick = () => send(text);
    return b;
  }));
}

function bubble(text, who = '') {
  const n = el('div', { className: `turn ${who}`, textContent: text });
  $('log').append(n);
  $('log').scrollTop = $('log').scrollHeight;
  return n;
}

async function send(message) {
  if (busy || !store || !message) return;
  busy = true;
  $('send').disabled = true;
  bubble(message, 'you');
  const out = bubble('Thinking…', 'wait');
  try {
    let used, saved;
    if (claude) ({ used, saved } = await claudeTurn(message, out));
    else {
      const turn = await basicTurn(store, message, state);
      ({ used, saved } = turn);
      out.textContent = turn.text;
    }
    out.classList.remove('wait');
    const fresh = saved.filter(s => !s.known), replaced = fresh.flatMap(s => s.replaced);
    const n = (k, word) => `${k} ${word}${k === 1 ? '' : 's'}`;
    const ids = new Set([...used.map(h => h.m.id), ...fresh.map(s => s.item.id)]);
    const notes = [used.length && `used ${n(used.length, 'memory').replace('memorys', 'memories')}`, fresh.length && `saved ${fresh.length}`, replaced.length && `replaced ${replaced.length}`].filter(Boolean).join(', ');
    if (notes) $('log').append(el('p', { className: 'used', textContent: notes[0].toUpperCase() + notes.slice(1) }));
    save();
    drawWall(ids);
  } catch (e) {
    console.error(e);
    out.classList.remove('wait');
    out.textContent = claude ? claude.explain(e) : 'Something went wrong with that message. Try again.';
  } finally {
    busy = false;
    $('send').disabled = false;
    $('log').scrollTop = $('log').scrollHeight;
  }
}

async function claudeTurn(message, out) {
  // Claude decides what is relevant, so it gets a wider and looser set than the built-in replies do.
  const { hits } = await store.rank(message, state.day);
  const near = hits.slice(0, 12).map(h => h.m);
  const day = state.day;
  const [facts] = await Promise.all([
    claude.readFacts({ message, existing: near.filter(m => !m.replacedBy), day }).catch(e => e),
    claude.reply({ history, message, memories: near, day }, t => {
      out.classList.remove('wait');
      out.textContent = t;
      $('log').scrollTop = $('log').scrollHeight;
    }).then(t => { out.textContent = t; }),
  ]);
  if (facts instanceof Error) {
    $('log').append(el('p', { className: 'used', textContent: claude.explain(facts) }));
    return { used: [], saved: [] };
  }
  return { used: [], saved: await store.add(facts, state) };
}

$('say').onsubmit = e => {
  e.preventDefault();
  const text = $('message').value.trim();
  if (!text || busy) return;
  $('message').value = '';
  send(text);
};
$('message').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('say').requestSubmit(); }
};

$('keyform').onsubmit = async e => {
  e.preventDefault();
  const key = $('apikey').value.trim();
  if (busy) return;
  history = [];
  if (!key) { claude = null; $('keynote').textContent = 'No key entered. The bot uses its built-in replies.'; return; }
  const mod = await import('./claude.js');
  claude = { ...mod.connect(key), explain: mod.explain };
  $('apikey').value = '';
  $('keynote').textContent = 'Claude now writes the replies. To go back, press “Use Claude” with the box empty.';
};

/* ---------- Test scores ---------- */

const pct = t => Math.round(100 * t.right / t.asked);
const bar = (name, t, best) => {
  const n = el('div', { className: 'bar' + (best ? ' best' : '') }, el('span', { textContent: name }), el('b', { textContent: pct(t) + '%' }), el('i'));
  n.style.setProperty('--w', pct(t) + '%');
  return n;
};
json('eval/results-test.json').then(r => {
  const best = 'Long-term memory';
  $('scorenote').textContent = `Three invented people talk to the bot over 15 sessions. Later it gets ${r[best].all.questions} questions about them, each worded three ways and asked on two days. The built-in rules were not tuned on these people. A bot without memory still scores on questions where “I don't know” is right.`;
  $('bars').append(...Object.entries(r).map(([name, t]) => bar(name, t.all, name === best)));
  const names = { recall: 'Details from one session', combine: 'Facts from several sessions', update: 'Facts that changed', time: 'Dates and lengths of time', unknown: 'Things it was never told' };
  $('kinds').append(...Object.entries(names).map(([k, name]) => bar(name, r[best][k])));
}).catch(() => { $('scores').hidden = true; });

start().catch(e => {
  console.error(e);
  $('bar').hidden = true;
  $('status').textContent = location.protocol === 'file:'
    ? 'Open this page through a web server or GitHub Pages. It cannot load the model from a file.'
    : 'The memory model did not load. Check your connection and reload.';
});
