import test from 'node:test';
import assert from 'node:assert/strict';
import { extractFacts, findSlot, MemoryStore } from '../memory.js';
import { basicTurn, DONT_KNOW, toYou } from '../reply.js';
import { nodeEmbedder } from '../scripts/node-embedder.mjs';

const embed = await nodeEmbedder();
const talk = async (store, message, day) => (await basicTurn(store, message, { day, session: 1 })).text;
const reopen = store => new MemoryStore(embed, JSON.parse(JSON.stringify(store)));

test('keeps facts, skips questions and small talk', () => {
  const texts = m => extractFacts(m).map(f => f.text);
  assert.deepEqual(texts('Hi! I live in Napier and I work at Xero. Where should I eat?'), ['I live in Napier.', 'I work at Xero.']);
  assert.deepEqual(texts('Thanks!'), []);
  assert.deepEqual(texts('Paris is the capital of France.'), []);
  assert.deepEqual(texts('I have a dog. He is called Max.'), ['I have a dog. He is called Max.']);
});

test('names the slot of one-value facts', () => {
  assert.deepEqual(findSlot('I just moved to Napier.'), { slot: 'home', value: 'Napier' });
  assert.deepEqual(findSlot('My flight has been moved to 5 May.'), { slot: 'flight date', value: '5 May' });
  assert.equal(findSlot('My sister is a nurse.'), null);
});

test('a new home replaces the old one, and survives being saved and reopened', async () => {
  let store = new MemoryStore(embed);
  await talk(store, 'I live in Napier.', '2026-01-01');
  store = reopen(store);
  await talk(store, 'I moved to Nelson.', '2026-02-01');
  store = reopen(store);
  assert.equal(store.items.length, 2);
  assert.match(await talk(store, 'Where do I live?', '2026-03-01'), /Nelson/);
  assert.match(await talk(store, 'Where did I live before?', '2026-03-01'), /Napier/);
});

test('different people keep separate names', async () => {
  const store = new MemoryStore(embed);
  await talk(store, 'My sister is called Ana. My brother is called Leo.', '2026-01-01');
  assert.equal(store.current.length, 2);
});

test('does not know what it was not told, and forgets on request', async () => {
  const store = new MemoryStore(embed);
  assert.equal(await talk(store, 'Where do I live?', '2026-01-01'), DONT_KNOW);
  await talk(store, 'I live in Napier.', '2026-01-01');
  assert.equal(await talk(store, "What's my dog's name?", '2026-01-02'), DONT_KNOW);
  store.forget(store.items[0].id);
  assert.equal(await talk(store, 'Where do I live?', '2026-01-02'), DONT_KNOW);
});

test('saying the same thing twice keeps one memory', async () => {
  const store = new MemoryStore(embed);
  await talk(store, 'I love tramping.', '2026-01-01');
  assert.match(await talk(store, 'I love tramping!', '2026-01-02'), /already have/);
  assert.equal(store.items.length, 1);
});

test('speaks to the person', () => assert.equal(toYou("I'm late and my bus left without me."), "You're late and your bus left without you."));
