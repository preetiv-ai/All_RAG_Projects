// Replies without an AI model: quotes the memories that answer the question, or says it does not know.
import { extractFacts, namesIn, isQuestion, splitSentences } from './memory.js';
import { daysBetween, longDate, shortDate } from './dates.js';

export const DONT_KNOW = "I don't know. You haven't told me that, or I couldn't find it.";

const you = { i: 'you', "i'm": "you're", "i've": "you've", "i'll": "you'll", "i'd": "you'd", me: 'you', my: 'your', mine: 'yours', myself: 'yourself', am: 'are', we: 'you', "we're": "you're", "we've": "you've", our: 'your', us: 'you' };
export function toYou(text) {
  const s = text.replace(/\bI was\b/g, 'you were').replace(/[\p{L}]+(?:['’][\p{L}]+)?/gu, w => you[w.toLowerCase().replace('’', "'")] ?? w);
  return s[0].toUpperCase() + s.slice(1);
}

const plural = (n, unit) => `${n} ${unit}${n === 1 ? '' : 's'}`;
function gap(day, now) {
  const n = daysBetween(day, now), d = Math.abs(n);
  if (!n) return 'today';
  const span = d < 14 || d % 7 ? plural(d, 'day') : `${plural(d, 'day')} (${plural(d / 7, 'week')})`;
  return n > 0 ? `${span} ago` : `in ${span}`;
}

export function answerFrom(question, hits, now) {
  if (!hits.length) return DONT_KNOW;
  const timing = /\b(when|how long|how many (days|weeks|months)|what (day|date))\b/i.test(question);
  const line = ({ m }) => {
    const text = m.replacedBy ? `Earlier you said: “${m.text}”` : toYou(m.text);
    if (!timing && !m.eventDay) return `${text} (You told me on ${shortDate(m.day)}.)`;
    return m.eventDay
      ? `${text} That is ${longDate(m.eventDay)}, ${gap(m.eventDay, now)}.`
      : `${text} You told me on ${longDate(m.day)}, ${gap(m.day, now)}. You didn't give an exact date.`;
  };
  return hits.length === 1 ? line(hits[0]) : hits.map(h => '• ' + line(h)).join('\n');
}

/** One turn without an AI model: keep the facts, answer the questions. */
export async function basicTurn(store, message, { day, session }) {
  const facts = extractFacts(message, namesIn(store.items.map(m => m.text)));
  const saved = await store.add(facts, { day, session });
  const parts = [], used = [];
  for (const { item, replaced, known } of saved)
    parts.push(known ? `I already have that: ${toYou(item.text)}` : replaced.length ? `Updated. ${toYou(item.text)}` : `Got it. ${toYou(item.text)}`);
  for (const q of splitSentences(message).filter(isQuestion)) {
    const hits = await store.recall(q, day);
    used.push(...hits);
    parts.push(answerFrom(q, hits, day));
  }
  if (!parts.length) parts.push('I only keep facts you tell me about yourself, and answer questions about them. Try "I live in Napier" or "Where do I live?"');
  return { text: parts.join('\n'), used, saved };
}
