// The memory engine: decides what to keep, replaces facts that changed, and finds the ones a question needs.
// No page code and no network calls, so the same file runs in the browser and in the tests.
import { eventDay, dateRange } from './dates.js';
import { packVector, unpackVector } from './embed.js';

const STOP = new Set(`a about after again all also am an and any are as at be been before being but by can could did do does doing for from
get got had has have having he her here hers him his how i if in into is it its just like many me more most much my name named called call new no
not now of off old on one or our out over own please really remind remember s same she so some still t tell than that the their them then there
these they this those to too told up us use used very was we were what when where which who whose why will with would you your m re ve ll d
currently current last long time ago day date week month`.split(/\s+/));

const stem = w => w.length < 4 ? w : w.replace(/ies$/, 'y').replace(/(?<=[^s])s$/, '').replace(/(ing|ed)$/, '').replace(/(.)\1$/, '$1').replace(/e$/, '');
export const keywords = text => [...new Set((text.toLowerCase().replace(/['’]s\b/g, '').match(/[\p{L}\p{N}]+/gu) ?? []).filter(w => !STOP.has(w)).map(stem))];
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/* ---------- Deciding what to keep ---------- */

const ASKS = /^(so |and |ok(ay)?,? |hey,? |hi,? )*(who|what|whats|what's|when|where|which|why|how|do|does|did|is|are|am|was|were|can|could|would|will|should|have|has|tell me|remind me|list|show me|explain|write|help|give me|recommend|suggest)\b/i;
export const isQuestion = s => /\?\s*$/.test(s) || ASKS.test(s.trim());
const ABOUT_ME = /\b(i|i['’](m|ve|ll|d)|me|my|mine|we|we['’](re|ve|ll)|our|us)\b/i;
const CHAT = /^(i (think|guess|see|agree|understand|know)( so)?|thank(s| you).*|i['’]m (good|fine|ok(ay)?|great|back|here|sorry)|that['’]?s .*|let me .*)[.!\s]*$/i;
const PRONOUN = /^(he|she|they|it|his|her|their|its|both)\b/i;

const SENTENCE = /(?<=[.!?])\s+(?=[\p{L}\p{N}"“'(])/u;
const CLAUSE = /\s*;\s*|,?\s+(?:and|but)\s+(?=(?:i|i['’]\w+|my|we|we['’]\w+|our)\s)/i;
const split = (text, by) => text.split(by).map(s => s.trim()).filter(Boolean);
export const splitSentences = text => split(text.replace(/\s+/g, ' '), SENTENCE).map(s => s.replace(GREETING, ''));

const GREETING = /^(?:hi|hey|hello|kia ora|good (?:morning|afternoon|evening)|ok(?:ay)?|well|so|oh|btw|by the way)(?: there)?[,!]?\s+(?=\S)/i;
const clean = v => v.replace(/^(a|an|the)\s+/i, '').replace(/\s+(now|these days|at the moment|currently|instead|again)$/i, '').replace(/[.!,]+$/, '').trim();

// A slot is a fact that has one current value, such as "home". A newer value replaces the older one.
const SLOTS = [
  ['name', /\b(?:my name is|call me|i go by)\s+([\p{Lu}][\p{L}'’-]+(?: [\p{Lu}][\p{L}'’-]+)?)/u],
  ['home', /\bI(?:['’]m| am)? ?(?:now |currently |still )?(?:live|living|based|settled) (?:in|at)\s+([^,.;]+)/i],
  ['home', /\b(?:i|we)(?:['’]ve| have)?(?: just| recently| finally)? ?(?:moved|relocated|shifted) (?:back )?(?:from [\p{L} ]+? )?to\s+([^,.;]+)/iu],
  ['employer', /\bi(?:['’]m| am)? ?(?:now |currently |just )?work(?:ing)? (?:at|for)\s+([^,.;]+?)(?= as | in | on |[,.;]|$)/i],
  ['employer', /\bi(?:['’]ve| have)?(?: just| recently)? (?:joined|started (?:a new job |a job |work |working )?at|got a (?:new )?job at)\s+([^,.;]+?)(?= as | in | on | last | this |[,.;]|$)/i],
  ['employer', /\bi(?:['’]m| am)(?: now)? an? [\p{L} -]+? at (?!home|least|the moment)([\p{Lu}][^,.;]*?)(?= as | in | on |[,.;]|$)/iu],
  ['job', /\b(?:i(?:['’]m| am)? ?(?:now |currently )?work(?:ing)? (?:[^,.;]*? )?as|my (?:new )?(?:job|role) is|i got a (?:new )?job as|i(?:['’]ve| have)? (?:just )?(?:became|become|been promoted to)|i was promoted to)\s+([^,.;]+?)(?= at | for |[,.;]|$)/i],
  ['diet', /\bi(?:['’]m| am|['’]ve gone| have gone| went| became|['’]ve become)(?: now| a| mostly| fully)* (vegetarian|vegan|pescatarian|gluten[- ]free|dairy[- ]free|keto|halal|kosher)\b/i],
  ['diet', /\bi (eat (?:meat|fish|everything) again)/i],
  ['age', /\bi(?:['’]m| am| just turned| turned)(?: now)? (\d{1,3})(?: years old)?(?=[,.;!]|$)/i],
  ['car', /\bi(?:['’]m| am)?(?: now| currently)? driv(?:e|ing) an?\s+([^,.;]+)/i],
  ['reading', /\bi(?:['’]m| am)(?: now| currently)? reading\s+([^.;]+)/i],
];
const WHEN = new RegExp(String.raw`^(?:now |due |booked for |set for )?(?:on |at |in )?(?:(?:next |this )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|(?:january|february|march|april|may|june|july|august|september|october|november|december)\b|tomorrow|\d{1,2}(?::\d\d)? ?(?:am|pm))`, 'i');
const ONE_VALUE = /(favou?rite .+|birthday|goal|target|budget|deadline|address|phone|email|password hint|shoe size|size|flight|gym|dentist|doctor|gp|bank|commute|star sign|blood type|manager|boss|partner|flatmate|landlord)$/i;

const HEAD = s => (s.match(/\b(?:my|our) ([\p{L} -]+?) (?:is|are|was|were)\b/iu) ?? s.match(/\b(?:changed|switched|swapped) (?:my|our) ([\p{L} -]+?) (?:to|for)\b/iu))?.[1].toLowerCase() ?? null;

/** Which one-value fact a sentence states, as { slot, value }, or null. */
export function findSlot(s) {
  for (const [slot, re] of SLOTS) {
    const m = s.match(re);
    if (m) return { slot, value: clean(m[1]) };
  }
  let m = s.match(/\bmy ([\p{L} '’-]+?)(?:['’]s name)? (?:is|are) (?:called|named) ([^,.;]+)/iu) ?? s.match(/\bmy ([\p{L} -]+?)['’]s name is ([^,.;]+)/iu);
  if (m) return { slot: `${m[1].toLowerCase()} name`, value: clean(m[2]) };
  m = s.match(/\bmy ([\p{L} -]+?) (?:is|are|will be|has been|have been|was|got|has|have)(?: now| actually)? (?:(?:moved|changed|pushed back|pushed|brought forward|rescheduled|shifted) (?:to|until) )?([^,;]+)/iu)
    ?? s.match(/\bi(?:['’]ve| have)?(?: just)? (?:changed|switched|moved|rescheduled) my ([\p{L} -]+?) (?:to|until) ([^,;]+)/iu);
  if (!m) return null;
  const noun = m[1].toLowerCase().replace(/^(new|current|next) /, '').replace(/favorite/, 'favourite'), value = clean(m[2]);
  if (WHEN.test(value)) return { slot: `${noun} date`, value };
  return ONE_VALUE.test(noun) ? { slot: noun, value } : null;
}

const ENDED = /\b(no longer|any ?more|stopped|quit|gave up|given up|sold my|got rid of|broke up|cancelled|canceled|don['’]t have .* now)\b/i;
const CHANGED = /\b(now|actually|instead|these days|changed|switched|turns out|not .* but)\b/i;

/** Names the person has already mentioned, so "Pickle needs tablets" counts as being about them. */
export const namesIn = texts => new Set(texts.flatMap(t => [...t.matchAll(/(?<=[\p{L}\p{N},'’] )(?!I\b)\p{Lu}[\p{L}]+/gu)].map(m => m[0])));

/** The rule-based reader: which parts of a message are facts worth keeping. */
export function extractFacts(message, known = new Set()) {
  const facts = [];
  let before = '';
  for (const sentence of splitSentences(message)) for (const s of isQuestion(sentence) ? [sentence] : split(sentence, CLAUSE)) {
    const follows = PRONOUN.test(s) && before;
    const mine = ABOUT_ME.test(sentence) || (s.match(/\p{Lu}\p{L}+/gu) ?? []).some(w => known.has(w))
      || eventDay(s, '2026-01-01'); // "The oven broke yesterday" is an event worth keeping
    if (!isQuestion(s) && !CHAT.test(s) && keywords(s).length && (mine || follows)) {
      const text = follows ? `${before} ${s}` : s;
      if (follows && facts.at(-1)?.text === before) facts.pop();
      const slot = findSlot(s) ?? (follows ? findSlot(before) : null);
      facts.push({ text: /[.!?]$/.test(text) ? text : text + '.', ...slot });
      before = facts.at(-1).text;
    } else before = '';
  }
  return facts;
}

/* ---------- Reading a question ---------- */

// Question wording that points at a slot. Everything else relies on meaning alone.
const HINTS = [
  ['name', /\b(my name|who am i|call me)\b/i],
  ['home', /\b(where|what|which)\b.*\b(live|lived|living|based)\b|\bwhere\b.*\bhome\b|\b(my home|home town|hometown|which city|what city|which town|what town)\b/i],
  ['employer', /\bwhere\b.*\bwork(ing)?\b(?! (out|on))|\bwho\b.*\bwork for|\b(my employer|which company|what company|my workplace)\b/i],
  ['job', /\b(my job|my role|my occupation|job title|for a living|what.*\bwork as)\b/i],
  ['diet', /\b(my diet|eat meat|vegetarian|vegan|dietary)\b/i],
  ['age', /\b(how old am i|my age)\b/i],
  ['car', /\b(my car|i driv(e|ing))\b/i],
  ['reading', /\b(what|which).*\breading\b/i],
];
const EARLIER = /\b(used? to|before|previous(ly)?|former(ly)?|originally|prior|earlier|old (job|address|home|employer|car|boss|manager)|at first|change from)\b/i;
const OVERVIEW = /\b(know|tell me|said|told you|remember|mentioned) (anything |everything )?about\b/i;
const RELATIVES = new Set(['partner', 'boss', 'manager', 'friend', 'family', 'house', 'home', 'place', 'pet', 'job', 'work', 'role', 'life']);

export function readQuestion(q, now) {
  const slots = HINTS.filter(([, re]) => re.test(q)).map(([s]) => s);
  const owned = [...q.toLowerCase().matchAll(/\bmy ((?:[a-z]+ ){0,2}?[a-z]+)(?=['’]s| (?:is|are|was|were|called|named|do|does|on|in|at|for|have|has|like|live|work|start|change|move|now|before|again|current)\b|[?.,!]|$)/g)].map(m => m[1]);
  // Names inside the question, such as "Sydney" in "When is my flight to Sydney?"
  const names = [...q.matchAll(/(?<=[\p{L}\p{N},'’] )(?!I\b)\p{Lu}[\p{L}]+/gu)].flatMap(m => keywords(m[0]));
  const earlier = EARLIER.test(q);
  return { slots, owned, names: earlier ? [] : names, words: keywords(q), earlier, overview: OVERVIEW.test(q), range: dateRange(q, now) };
}

/* ---------- The store ---------- */

export const SETTINGS = {
  answer: 0.34,   // below this score the bot says it does not know
  near: 0.12,     // other memories this close to the best one are mentioned too
  wordWeight: 0.25,
  slotBonus: 0.35,
  missingNoun: 0.14,   // the question says "my dog" and the memory has no dog
  otherName: 0.5,      // the question names Sydney and the memory does not
  fallback: 0.1,       // extra score a replaced memory needs when nothing current answers
  sameFact: 0.93, // two sentences this alike are the same fact
  update: 0.62,   // with a word such as "now", two sentences this alike are an update
};

export class MemoryStore {
  /** @param embed function from a list of texts to a list of unit vectors */
  constructor(embed, saved = [], { updates = true } = {}) {
    this.embed = embed;
    this.updates = updates;
    this.items = saved.map(m => ({ ...m, vec: unpackVector(m.vec) }));
  }

  toJSON() { return this.items.map(m => ({ ...m, vec: packVector(m.vec) })); }
  get current() { return this.items.filter(m => !m.replacedBy && !m.ended); }

  /** Saves facts said on `day`. Returns what happened to each one. */
  async add(facts, { day, session }) {
    const vecs = facts.length ? await this.embed(facts.map(f => f.text)) : [];
    const log = [];
    for (const [i, f] of facts.entries()) {
      const item = {
        id: 'm' + (1 + Math.max(0, ...this.items.map(m => +m.id.slice(1)))),
        text: f.text, slot: f.slot ?? null, value: f.value ?? null, day, session,
        eventDay: eventDay(f.text, day), replacedBy: null, ended: null, vec: vecs[i],
      };
      if (!this.updates) { this.items.push(item); log.push({ item, replaced: [] }); continue; }

      const twin = this.current.find(m => dot(m.vec, item.vec) > SETTINGS.sameFact && m.slot === item.slot && sameNumbers(m, item) && (!item.slot || same(m.value, item.value)));
      if (twin) { log.push({ item: twin, known: true, replaced: [] }); continue; }

      const replaced = f.replaces ? this.current.filter(m => f.replaces.includes(m.id)) : this.outdatedBy(item);
      if (ENDED.test(item.text) && !item.slot) item.closes = true;
      this.items.push(item);
      for (const m of replaced) m.replacedBy = item.id;
      log.push({ item, replaced });
    }
    return log;
  }

  /** Current memories that a new one makes out of date. */
  outdatedBy(item) {
    if (item.slot) return this.current.filter(m => m.slot === item.slot && !same(m.value, item.value));
    // "Our best seller is X", later "our best seller is now Y".
    const head = CHANGED.test(item.text) && HEAD(item.text);
    const sameHead = head ? this.current.filter(m => !m.slot && HEAD(m.text) === head) : [];
    if (sameHead.length) return sameHead;
    const words = keywords(item.text).filter(w => !/^\d+$/.test(w));
    const near = this.current.map(m => ({ m, sim: dot(m.vec, item.vec), shared: keywords(m.text).filter(w => words.includes(w)).length }))
      .sort((a, b) => b.sim - a.sim);
    if (ENDED.test(item.text)) return near.filter(x => x.shared && x.sim > 0.45).slice(0, 1).map(x => x.m);
    const top = near.find(x => x.shared);
    if (!top) return [];
    // The same sentence with a new number ("I've run 10 parkruns", then 12).
    const recount = top.sim > 0.75 && !sameNumbers(top.m, item) && numbers(top.m.text).length && numbers(item.text).length;
    return recount || (CHANGED.test(item.text) && top.sim > SETTINGS.update) ? [top.m] : [];
  }

  /** Every memory with a score for this question, best first. */
  async rank(question, now) {
    const q = readQuestion(question, now);
    const [qv] = await this.embed([question]);
    // Rare words say more than common ones.
    const texts = this.items.map(m => new Set(keywords(`${m.text} ${m.slot ?? ''}`)));
    const rarity = w => Math.log(1 + this.items.length / (1 + texts.filter(t => t.has(w)).length));
    const total = q.words.reduce((s, w) => s + rarity(w), 0) || 1;
    const hits = this.items.map((m, i) => {
      let score = dot(qv, m.vec) + SETTINGS.wordWeight * q.words.reduce((s, w) => s + (texts[i].has(w) ? rarity(w) : 0), 0) / total;
      if (m.slot && q.slots.includes(m.slot)) score += SETTINGS.slotBonus;
      // "my dog" must not be answered from a memory about a cat.
      const nouns = q.owned.flatMap(keywords).filter(w => !RELATIVES.has(w));
      const missing = nouns.length && !q.slots.includes(m.slot) ? nouns.some(w => !texts[i].has(w)) : false;
      const otherName = q.names.length && !q.names.some(w => texts[i].has(w));
      if (missing) score -= SETTINGS.missingNoun;
      if (otherName) score -= SETTINGS.otherName;
      return { m, score };
    });
    return { q, hits: hits.sort((a, b) => b.score - a.score) };
  }

  /** The memories to use for a question. An empty list means "I don't know". */
  async recall(question, now, { k = 5, floor = SETTINGS.answer } = {}) {
    let { q, hits } = await this.rank(question, now);
    if (this.updates) {
      const old = m => m.replacedBy || m.ended;
      const [now, past] = [hits.filter(h => !old(h.m)), hits.filter(h => old(h.m))];
      const ok = (list, min = floor) => list.length && list[0].score >= min;
      // Replaced memories are used when asked for, or when nothing current answers: a replaced
      // sentence can hold a second fact that is still true.
      hits = (q.earlier && ok(past)) || (!ok(now) && ok(past, floor + SETTINGS.fallback)) ? past : now;
    }
    if (q.range) {
      const inside = d => d && d >= q.range[0] && d <= q.range[1];
      hits = hits.filter(h => inside(h.m.eventDay ?? h.m.day));
    }
    if (!hits.length || hits[0].score < floor) return [];
    // "What do you know about Mia?" wants every memory that mentions her, not only the closest.
    // Names in the best match count too, so asking about "my greyhound" also finds "Pickle".
    const about = q.overview ? [...q.words, ...[...namesIn([hits[0].m.text])].flatMap(keywords)] : [];
    const mentions = m => about.some(w => keywords(m.text).includes(w));
    return hits.filter(h => mentions(h.m) || (h.score >= floor && h.score >= hits[0].score - SETTINGS.near)).slice(0, k);
  }

  forget(id) {
    this.items = this.items.filter(m => m.id !== id);
    for (const m of this.items) if (m.replacedBy === id) m.replacedBy = null;
  }
}

const same = (a, b) => (a ?? '').toLowerCase() === (b ?? '').toLowerCase();
const numbers = t => t.match(/\d+(?:[.,:]\d+)*/g) ?? [];
const sameNumbers = (a, b) => numbers(a.text).join() === numbers(b.text).join();
