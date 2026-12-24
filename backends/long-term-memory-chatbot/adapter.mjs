// Long-term memory chatbot: keeps what you tell it, on this computer, after the app closes.
import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { dataDir, today, UserError } from '../../hub/sdk.mjs';
import { nodeEmbedder } from '../../projects/long-term-memory-chatbot/scripts/node-embedder.mjs';
import { MemoryStore } from '../../projects/long-term-memory-chatbot/memory.js';
import { basicTurn } from '../../projects/long-term-memory-chatbot/reply.js';
import { addDays, longDate, shortDate } from '../../projects/long-term-memory-chatbot/dates.js';

const FILE = path.join(dataDir('long-term-memory-chatbot'), 'memories.json');
const embed = await nodeEmbedder();
const saved = existsSync(FILE) ? JSON.parse(readFileSync(FILE, 'utf8')) : { memories: [], session: 0, ahead: 0 };
let store = new MemoryStore(embed, saved.memories);
let { session, ahead } = saved, talk = [];
session += 1; // starting the app starts a session

function save() {
  writeFileSync(FILE + '.part', JSON.stringify({ memories: store.toJSON(), session, ahead }));
  renameSync(FILE + '.part', FILE);
}
const wall = () => ({ type: 'checks', title: `Everything it remembers (${store.current.length})`, closed: true, items: [...store.items].reverse().map((m) => ({
  status: m.replacedBy || m.ended ? 'muted' : 'good', label: m.replacedBy || m.ended ? 'Replaced' : 'Current', text: m.text, detail: `Session ${m.session}, ${shortDate(m.day)}` })) });

export async function run(inputs, ctx) {
  if (inputs.action === 'erase') {
    store = new MemoryStore(embed); session = 1; ahead = 0; talk = []; save();
    return [{ type: 'answer', text: 'All memories are erased.' }];
  }
  if (inputs.action === 'week' || inputs.action === 'half-year') {
    ahead += inputs.action === 'week' ? 7 : 182; session += 1; talk = []; save();
    return [{ type: 'answer', text: `New session. For this chat, today is now ${longDate(addDays(today(), ahead))}. Only the memories came along.` }, wall()];
  }
  const message = String(inputs.message ?? '').trim();
  if (!message) throw new UserError('Type a message first.');
  const day = addDays(today(), ahead);
  if (ctx.writer === 'claude') {
    const claude = await import('../../projects/long-term-memory-chatbot/claude.js');
    try {
      const bot = claude.connect(ctx.claudeKey), memories = (await store.recall(message, day, { k: 8, floor: 0.2 })).map((h) => h.m);
      let sent = 0;
      const text = await bot.reply({ history: talk, message, memories, day }, (all) => { ctx.delta(all.slice(sent)); sent = all.length; });
      const facts = await bot.readFacts({ message, existing: store.current, day });
      await store.add(facts, { day, session });
      save();
      return [{ type: 'answer', text }, wall()];
    } catch (e) { throw new UserError(claude.explain(e)); }
  }
  const { text } = await basicTurn(store, message, { day, session });
  save();
  return [{ type: 'answer', text }, wall()];
}
