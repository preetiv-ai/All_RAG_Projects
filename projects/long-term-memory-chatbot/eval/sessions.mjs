// Plays each person's conversations one session at a time, then asks about them in later sessions.
//   node eval/sessions.mjs dev|test [--misses]
import { readFile, writeFile } from 'node:fs/promises';
import { MemoryStore, SETTINGS } from '../memory.js';
import { basicTurn, DONT_KNOW } from '../reply.js';
import { nodeEmbedder } from '../scripts/node-embedder.mjs';

const set = process.argv[2] ?? 'test';
const people = JSON.parse(await readFile(new URL(`conversations-${set}.json`, import.meta.url), 'utf8'));
// For tuning: --answer=0.3 changes a setting for this run.
for (const a of process.argv) { const m = a.match(/^--(\w+)=([\d.]+)$/); if (m) SETTINGS[m[1]] = +m[2]; }
const embed = await nodeEmbedder();

const BOTS = {
  'No memory': { forget: true },
  'Memory, never updated': { updates: false },
  'Long-term memory': { updates: true },
};

const right = (q, reply) => {
  const text = reply.toLowerCase();
  if (!q.want) return reply === DONT_KNOW;
  return q.want.every(w => text.includes(w.toLowerCase())) && !q.avoid.some(w => text.includes(w.toLowerCase()));
};

const results = {}, misses = [];
for (const [bot, opt] of Object.entries(BOTS)) {
  const tally = {};
  const count = (ability, answers) => {
    for (const key of [ability, 'all']) {
      const t = (tally[key] ??= { right: 0, asked: 0, steady: 0, questions: 0 });
      t.right += answers.filter(Boolean).length; t.asked += answers.length;
      t.steady += answers.every(Boolean); t.questions++;
    }
  };
  for (const p of people) {
    let saved = '[]';
    // Everything except the saved text is thrown away between sessions, as when the page is closed.
    const open = () => new MemoryStore(embed, opt.forget ? [] : JSON.parse(saved), opt);
    for (const [i, s] of p.sessions.entries()) {
      const store = open();
      for (const m of s.messages) await basicTurn(store, m, { day: s.day, session: i + 1 });
      saved = JSON.stringify(store);
    }
    for (const q of p.questions) {
      const answers = [];
      for (const day of p.ask) for (const text of q.ask) {
        const { text: reply } = await basicTurn(open(), text, { day, session: 99 });
        answers.push(right(q, reply));
        if (bot === 'Long-term memory' && !answers.at(-1) && day === p.ask[0]) misses.push(`${p.name} [${q.ability}] ${text}\n    wanted ${q.want ?? "don't know"}, got: ${reply.replace(/\n/g, ' / ')}`);
      }
      count(q.ability, answers);
    }
  }
  results[bot] = tally;
}

const pct = t => `${(100 * t.right / t.asked).toFixed(1)}% (${t.right}/${t.asked})`.padEnd(17);
const kinds = ['recall', 'combine', 'update', 'time', 'unknown', 'all'];
console.log(''.padEnd(24) + kinds.map(k => k.padEnd(17)).join('') + 'same right answer every time');
for (const [bot, t] of Object.entries(results)) console.log(bot.padEnd(24) + kinds.map(k => pct(t[k])).join('') + `${t.all.steady}/${t.all.questions}`);
if (process.argv.includes('--misses')) console.log('\n' + misses.join('\n'));
if (!process.argv.some(a => /^--\w+=/.test(a))) await writeFile(new URL(`results-${set}.json`, import.meta.url), JSON.stringify(results, null, 1));
