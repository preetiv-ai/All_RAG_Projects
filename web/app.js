// One page for every tool. Each tool's form comes from its manifest, and each result is a list of blocks.
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids.filter((k) => k != null && k !== '')); return n; };
const $ = (id) => document.getElementById(id);
const safe = (url) => /^https?:\/\//.test(url ?? '');
const tone = (t) => (t ? `t-${t}` : '');
const MAX_FILE = 25e6;
let tools = [], writers = {};
const views = new Map(); // one per opened tool, so its text and results stay when you switch

/* ---------- Result blocks ---------- */

const outside = (url, text) => el('a', { href: url, target: '_blank', rel: 'noopener', textContent: text });
function marked(text, part) {
  const at = part ? text.indexOf(part) : -1;
  return at < 0 ? [text] : [text.slice(0, at), el('mark', { textContent: part }), text.slice(at + part.length)];
}
function group(block, body) {
  if (!block.title) return body;
  if (!block.closed) return el('section', {}, el('h2', { textContent: block.title }), body);
  return el('details', { className: 'group' }, el('summary', { textContent: block.title }), body);
}
function save({ name, text }) {
  const b = el('button', { type: 'button', textContent: `Download ${name}` });
  b.onclick = () => {
    const a = el('a', { href: URL.createObjectURL(new Blob(['\ufeff' + text], { type: 'text/plain' })), download: name });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  return el('div', { className: 'actions' }, b);
}

const BLOCKS = {
  answer: (b) => el('p', { className: `answer ${b.text.length < 60 ? 'short' : ''} ${tone(b.tone)}` }, b.label ? el('small', { textContent: b.label }) : null, b.text),
  note: (b) => el('p', { className: `note ${tone(b.tone)}` }, b.text, ...(safe(b.url) ? [' ', outside(b.url, b.link || 'Open')] : [])),
  text: (b) => group(b, el('div', { className: b.mono ? 'mono' : 'body', textContent: b.text })),
  stats: (b) => el('dl', { className: 'stats' }, ...b.items.map((x) => el('div', {}, el('dt', { textContent: x.label }), el('dd', { textContent: x.value })))),
  sources: (b) => group(b, el('ul', { className: 'list' }, ...b.items.map((x, i) => {
    const d = el('details', {}, el('summary', {}, el('b', { textContent: `${i + 1}. ${x.title}` }), x.meta ? el('span', { className: 'meta', textContent: x.meta }) : null),
      el('div', { className: b.code ? 'body code' : 'body' }, ...marked(x.text, x.highlight)), safe(x.url) ? outside(x.url, 'Open the source') : null);
    d.open = b.open || (i === 0 && !b.closed);
    return el('li', {}, d);
  }))),
  checks: (b) => group(b, el('ul', { className: 'list' }, ...b.items.map((x) => el('li', { className: 'check' },
    el('strong', { className: tone(x.status), textContent: x.label }), el('p', { textContent: x.text }), x.detail ? el('p', { className: 'detail', textContent: x.detail }) : null)))),
  steps: (b) => group(b, el('ol', { className: 'steps' }, ...b.items.map((x) => el('li', {}, el('b', { textContent: x.title }),
    x.text ? el('div', { textContent: x.text }) : null, x.meta ? el('span', { className: 'meta', textContent: x.meta }) : null, safe(x.url) ? outside(x.url, 'Example on GitHub') : null)))),
  bars(b) {
    const top = Math.max(...b.items.map((x) => x.value), 0) || 1;
    return group(b, el('div', {}, ...b.items.map((x) => {
      const fill = el('i'); fill.style.width = `${(100 * Math.max(0, x.value)) / top}%`;
      return el('div', { className: 'bar' }, el('span', { textContent: x.label }), fill, el('span', { textContent: `${x.value}${b.unit === '%' ? '%' : ' ' + b.unit}` }));
    })));
  },
  table(b) {
    const hit = new Set((b.highlight ?? []).map(String));
    const table = el('div', { className: 'scroll', tabIndex: 0 }, el('table', {}, el('thead', {}, el('tr', {}, ...b.columns.map((c) => el('th', { scope: 'col', textContent: c })))),
      el('tbody', {}, ...b.rows.map((r, i) => el('tr', {}, ...r.map((c, j) => el('td', { textContent: c, className: hit.has(`${i},${j}`) ? 'hit' : '' })))))));
    return group(b, el('div', {}, table, b.note ? el('p', { className: 'small', textContent: b.note }) : null, b.download ? save(b.download) : null));
  },
};
const draw = (blocks) => blocks.map((b) => (BLOCKS[b.type] ? BLOCKS[b.type](b) : el('pre', { textContent: JSON.stringify(b, null, 1) })));

/* ---------- Files ---------- */

function base64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return btoa(s);
}
async function readFile(file) {
  if (file.size > MAX_FILE) throw new Error('That file is larger than 25 MB.');
  return { name: file.name, data: base64(new Uint8Array(await file.arrayBuffer())) };
}

/* ---------- One tool ---------- */

function buildField(tool, f) {
  const id = `${tool.id}-${f.name}`, pair = tool.fields.length === 2 && tool.fields.every((x) => x.type === 'textarea');
  let input;
  if (f.type === 'textarea') input = el('textarea', { rows: f.rows ?? 4 });
  else if (f.type === 'select') input = el('select', {}, ...f.options.map(([value, text]) => new Option(text, value)));
  else input = el('input', { type: { file: 'file', number: 'number', date: 'date' }[f.type] ?? 'text' });
  input.id = id;
  for (const k of ['placeholder', 'accept', 'min', 'max']) if (f[k] != null) input[k] = f[k];
  if (f.default != null) input.value = f.default;
  const box = el('div', { className: `field ${['text', 'textarea'].includes(f.type) && !pair ? 'wide' : ''}` }, el('label', { htmlFor: id, textContent: f.label }), input);
  return { f, input, box };
}

function buildView(tool) {
  const fields = tool.fields.map((f) => buildField(tool, f)), out = el('div', { className: 'out' });
  const go = el('button', { className: 'go', textContent: tool.button }), stop = el('button', { type: 'button', textContent: 'Stop', hidden: true });
  const history = [];
  let running = null;

  const writer = el('select', { id: `${tool.id}-writer` }, new Option(tool.replay ? 'Nobody: replay a saved run' : 'Nobody: quote the source', 'none'));
  if (tool.writers.includes('local')) writer.append(new Option(writers.local ? `Model on this computer: ${writers.local}` : 'Model on this computer (not running)', 'local'));
  if (tool.writers.includes('claude')) writer.append(new Option(writers.claude ? 'Claude (uses your paid API key)' : 'Claude (no API key set)', 'claude'));
  for (const o of writer.options) o.disabled = o.value !== 'none' && !writers[o.value];
  const extras = fields.filter((x) => x.f.writer);
  const showExtras = () => extras.forEach((x) => { x.box.hidden = writer.value === 'none'; });
  writer.onchange = showExtras; showExtras();

  const form = el('form', {}, ...fields.map((x) => x.box), el('div', { className: 'row' },
    tool.writers.length ? el('div', { className: 'field' }, el('label', { htmlFor: writer.id, textContent: 'Answers written by' }), writer) : null, go, stop));

  async function collect() {
    const inputs = {};
    for (const { f, input } of fields) {
      const file = input.files?.[0];
      if (f.type === 'file') { if (file) inputs[f.name] = await readFile(file); }
      else inputs[f.name] = input.value;
    }
    return inputs;
  }

  async function run(fixed, label) {
    if (running) return;
    const mine = running = new AbortController();
    go.disabled = true; stop.hidden = false;
    const wait = el('p', { className: 'wait', role: 'status', textContent: 'Working' }), live = el('p', { className: 'answer' });
    const area = el('div', {}, wait);
    const said = label ?? (tool.chat ? fields[0].input.value.trim() : '');
    if (tool.chat) out.append(el('article', { className: 'turn' }, el('p', { className: 'said', textContent: said }), area));
    else out.replaceChildren(area);
    try {
      const inputs = fixed ?? await collect();
      const reply = await fetch(`/api/solutions/${tool.id}/run`, {
        method: 'POST', headers: { 'content-type': 'application/json' }, signal: mine.signal,
        body: JSON.stringify({ inputs, writer: fixed ? 'none' : writer.value, history: tool.chat ? history.slice(-12) : [] }) });
      if (!reply.ok) {
        const { detail } = await reply.json().catch(() => ({}));
        throw new Error(typeof detail === 'string' ? detail : `The app returned an error (${reply.status}).`);
      }
      let rest = '', done = false;
      const handle = (event) => {
        if (event.event === 'status') wait.textContent = event.text;
        else if (event.event === 'delta') { if (!live.isConnected) area.append(live); live.append(event.text); }
        else if (event.event === 'error') throw new Error(event.message);
        else {
          done = true;
          area.replaceChildren(...draw(event.blocks));
          if (tool.chat && !fixed) {
            history.push({ role: 'user', content: said }, { role: 'assistant', content: event.blocks.find((b) => b.type === 'answer')?.text || '(no answer)' });
            fields[0].input.value = '';
          }
        }
      };
      for (const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader(); ;) {
        const { done: end, value } = await reader.read();
        if (end) break;
        const lines = (rest + value).split('\n');
        rest = lines.pop();
        for (const line of lines) if (line) handle(JSON.parse(line));
      }
      if (!done) throw new Error('The answer was cut off. Try again.');
    } catch (e) {
      wait.remove();
      area.append(el('p', { className: e.name === 'AbortError' ? 'note' : 'error', role: 'alert', textContent: e.name === 'AbortError' ? 'Stopped.' : e instanceof TypeError ? 'The app is not answering. Check that it is still running.' : e.message }));
    } finally {
      running = null; go.disabled = false; stop.hidden = true;
      if (tool.chat) area.parentElement.scrollIntoView({ block: 'nearest' });
    }
  }
  form.onsubmit = (e) => { e.preventDefault(); run(); };
  stop.onclick = () => running?.abort();

  function use(example) {
    if (running) return;
    for (const x of fields) {
      const value = example.inputs[x.f.name];
      x.input.value = value ?? x.f.default ?? (x.f.type === 'select' ? x.f.options[0][0] : '');
    }
    run();
  }

  const buttons = tool.examples.map((x) => { const b = el('button', { type: 'button', textContent: x.label }); b.onclick = () => use(x); return b; });
  const actions = (tool.actions ?? []).map((a) => { const b = el('button', { type: 'button', textContent: a.label }); b.onclick = () => { if (!a.confirm || confirm(a.confirm)) run(a.inputs, a.label); }; return b; });
  const top = [el('h1', { textContent: tool.title }), el('p', { className: 'lead', textContent: tool.summary }),
    el('div', { className: 'examples' }, el('span', { textContent: 'Try' }), ...buttons)];
  const about = el('section', { className: 'about' },
    el('div', {}, el('h2', { textContent: 'How it works' }), el('ol', { className: 'steps' }, ...tool.how.map((t) => el('li', { textContent: t })))),
    el('div', {}, el('h2', { textContent: 'How far to trust it' }), el('p', { textContent: tool.result }), el('h2', { textContent: 'What it teaches' }), el('p', { textContent: tool.teaches })));
  const extra = actions.length ? [el('div', { className: 'actions' }, ...actions)] : [];
  return el('div', {}, ...top, ...(tool.chat ? [out, form, ...extra] : [form, ...extra, out]), about);
}

/* ---------- Moving around ---------- */

const categories = () => [...new Set(tools.map((t) => t.category))];
function home() {
  return el('div', { className: 'home' }, el('h1', { textContent: `${tools.length} RAG projects in one place` }),
    el('p', { className: 'lead', textContent: 'RAG means a system looks things up before it answers. Pick a tool, try an example, then use your own text. Each one runs as its own program behind this page.' }),
    ...categories().map((c) => el('section', {}, el('h2', { textContent: c }), el('div', { className: 'board' },
      ...tools.filter((t) => t.category === c).map((t) => el('a', { href: `#/${t.id}` }, el('b', { textContent: t.title }), el('span', { textContent: t.summary })))))),
    el('section', {}, el('h2', { textContent: 'Written answers' }), el('p', { className: 'note', style: 'margin-top:12px', textContent:
      (writers.local ? `A model on this computer is ready: ${writers.local}. ` : 'No model is running on this computer. Install Ollama and run "ollama pull qwen2.5:3b" to add one for free. ')
      + (writers.claude ? 'Claude is ready and uses your paid API key.' : 'To use Claude, set ANTHROPIC_API_KEY before starting the app.')
      + ' Every tool also works without a language model, by quoting its sources or replaying a saved run.' })));
}
function list() {
  const q = $('filter').value.trim().toLowerCase(), now = location.hash.slice(2);
  const found = tools.filter((t) => `${t.title} ${t.summary} ${t.teaches} ${t.how.join(' ')} ${t.category}`.toLowerCase().includes(q));
  $('list').replaceChildren(...categories().flatMap((c) => {
    const own = found.filter((t) => t.category === c);
    return own.length ? [el('h2', { textContent: c }), el('ul', {}, ...own.map((t) => {
      const a = el('a', { href: `#/${t.id}`, textContent: t.title });
      if (t.id === now) a.setAttribute('aria-current', 'page');
      return el('li', {}, a);
    }))] : [];
  }), ...(found.length ? [] : [el('p', { textContent: 'No tool matches that.' })]));
}
function route() {
  const tool = tools.find((t) => t.id === location.hash.slice(2)), key = tool?.id ?? '';
  if (!views.has(key)) views.set(key, tool ? buildView(tool) : home());
  $('main').replaceChildren(views.get(key));
  document.title = tool ? `${tool.title} | RAG projects` : 'RAG projects';
  $('tools').classList.remove('open'); $('menu').setAttribute('aria-expanded', 'false');
  list();
  scrollTo(0, 0);
}
$('menu').onclick = () => $('menu').setAttribute('aria-expanded', $('tools').classList.toggle('open'));
$('filter').oninput = list;
addEventListener('hashchange', () => { route(); $('main').focus({ preventScroll: true }); });

try {
  const reply = await fetch('/api/solutions');
  ({ solutions: tools, writers } = await reply.json());
  route();
} catch {
  $('main').replaceChildren(el('p', { className: 'error', textContent: 'The app is not answering. Start it again with: python start.py' }));
}
