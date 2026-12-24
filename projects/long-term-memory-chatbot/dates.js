// Date helpers. Days are plain "YYYY-MM-DD" strings, so time zones cannot shift them.

const DAYS = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'];
const MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const NUMBERS = { a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10 };
const MONTH = MONTHS.map(m => m.slice(0, 3)).join('|');

const utc = day => new Date(day + 'T00:00:00Z');
export const addDays = (day, n) => new Date(utc(day).getTime() + n * 864e5).toISOString().slice(0, 10);
export const daysBetween = (from, to) => Math.round((utc(to) - utc(from)) / 864e5);
export const longDate = day => utc(day).toLocaleDateString('en-NZ', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
export const shortDate = day => utc(day).toLocaleDateString('en-NZ', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
export const localToday = (d = new Date()) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

const iso = (y, m, d) => {
  const day = `${y}-${String(m + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
  const t = utc(day);
  return t.getUTCMonth() === m && t.getUTCDate() === d ? day : null;
};
const addMonths = (day, n) => {
  const [y, m, d] = day.split('-').map(Number);
  const last = new Date(Date.UTC(y, m - 1 + n + 1, 0)).getUTCDate();
  return new Date(Date.UTC(y, m - 1 + n, Math.min(d, last))).toISOString().slice(0, 10);
};
const step = (day, n, unit) =>
  unit === 'day' ? addDays(day, n) : unit === 'week' ? addDays(day, 7 * n) : addMonths(day, unit === 'month' ? n : 12 * n);

const PAST = /\b(was|were|went|did|had|got|started|finished|ran|met|bought|saw|moved|\w+ed)\b/i;
// "My appointment was moved to 6 July" is about a day still to come.
const RESCHEDULED = /(?<!\b(?:i|we)(?:['’]ve| have)?(?: just| recently)? )\b(?:moved|pushed|changed|switched|shifted|rescheduled|booked|scheduled|delayed|postponed)\b/gi;
const past = t => PAST.test(t.replace(/\b(?:was|were|has been|have been|had|got) (?=moved|pushed|changed|switched|shifted|rescheduled|booked|scheduled|delayed|postponed)/gi, '').replace(RESCHEDULED, ''));

/** The exact day a sentence talks about, worked out from the day it was said, or null. */
export function eventDay(text, said) {
  const t = text.toLowerCase();
  let m;
  if (/\bday before yesterday\b/.test(t)) return addDays(said, -2);
  if (/\byesterday\b|\blast night\b/.test(t)) return addDays(said, -1);
  if (/\bday after tomorrow\b/.test(t)) return addDays(said, 2);
  if (/\btomorrow\b/.test(t)) return addDays(said, 1);
  if (/\b(today|tonight|this (morning|afternoon|evening))\b/.test(t)) return said;

  if ((m = t.match(/\b(\d{4})-(\d\d)-(\d\d)\b/))) return iso(+m[1], m[2] - 1, +m[3]);
  const dm = t.match(new RegExp(`\\b(\\d{1,2})(?:st|nd|rd|th)?(?: of)? (${MONTH})[a-z]*(?:,? (\\d{4}))?\\b`));
  const md = !dm && t.match(new RegExp(`\\b(${MONTH})[a-z]* (\\d{1,2})(?:st|nd|rd|th)?\\b(?:,? (\\d{4}))?`));
  if (dm || md) {
    const d = +(dm ? dm[1] : md[2]), mon = MONTHS.findIndex(x => x.startsWith(dm ? dm[2] : md[1])), y = (dm || md)[3];
    if (y) return iso(+y, mon, d);
    const year = +said.slice(0, 4);
    // No year given: take the nearest one that fits the tense.
    const days = [year - 1, year, year + 1].map(x => iso(x, mon, d)).filter(Boolean);
    return (past(t) ? days.filter(x => x <= said).at(-1) : days.find(x => x >= said)) ?? null;
  }

  const count = `(\\d+|${Object.keys(NUMBERS).join('|')})`;
  if ((m = t.match(new RegExp(`\\b${count} (day|week|month|year)s? ago\\b`)))) return step(said, -(NUMBERS[m[1]] ?? +m[1]), m[2]);
  if ((m = t.match(new RegExp(`\\bin ${count} (day|week|month|year)s?\\b(?! time)|\\bin ${count} (day|week|month|year)s?[’']? time\\b`))))
    return step(said, NUMBERS[m[1] ?? m[3]] ?? +(m[1] ?? m[3]), m[2] ?? m[4]);

  if ((m = t.match(new RegExp(`\\b(last|next|this|on)\\s+(${DAYS.join('|')})\\b(?!s)`)))) {
    const gap = (DAYS.indexOf(m[2]) - utc(said).getUTCDay() + 7) % 7;
    const back = m[1] === 'last' || (m[1] === 'on' && past(t));
    return addDays(said, back ? gap - 7 : gap || 7);
  }
  return null;
}

/** A stretch of time named in a question, as [first day, last day], or null. */
export function dateRange(text, now) {
  const t = text.toLowerCase();
  const monday = addDays(now, -((utc(now).getUTCDay() + 6) % 7));
  const month = day => [day.slice(0, 8) + '01', addDays(addMonths(day.slice(0, 8) + '01', 1), -1)];
  if (/\byesterday\b/.test(t)) return [addDays(now, -1), addDays(now, -1)];
  if (/\blast week\b/.test(t)) return [addDays(monday, -7), addDays(monday, -1)];
  if (/\bthis week\b/.test(t)) return [monday, addDays(monday, 6)];
  if (/\blast month\b/.test(t)) return month(addMonths(now, -1));
  if (/\bthis month\b/.test(t)) return month(now);
  const m = t.match(new RegExp(`\\b(?:in|during|last) (${MONTHS.join('|')})(?: (\\d{4}))?\\b`));
  if (!m) return null;
  let y = +(m[2] ?? now.slice(0, 4));
  const start = () => iso(y, MONTHS.indexOf(m[1]), 1);
  if (!m[2] && start() > now) y--;
  return month(start());
}
