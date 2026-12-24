// Checks the requests and the handling of replies against a stand-in for the Anthropic API. No key, no network.
import test from 'node:test';
import assert from 'node:assert/strict';
import { connect, explain } from '../claude.js';

const usage = { input_tokens: 1, output_tokens: 1 };
const message = (text, stop_reason = 'end_turn') => ({ id: 'msg_1', type: 'message', role: 'assistant', model: 'claude-opus-5-6', content: [{ type: 'text', text }], stop_reason, stop_sequence: null, usage });
const sse = text => [
  ['message_start', { message: { ...message(''), content: [], stop_reason: null } }],
  ['content_block_start', { index: 0, content_block: { type: 'text', text: '' } }],
  ...text.split(/(?<= )/).map(t => ['content_block_delta', { index: 0, delta: { type: 'text_delta', text: t } }]),
  ['content_block_stop', { index: 0 }],
  ['message_delta', { delta: { stop_reason: 'end_turn', stop_sequence: null }, usage }],
  ['message_stop', {}],
].map(([type, data]) => `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`).join('');

function fake(respond) {
  const sent = [];
  const fetch = async (_, init) => { const body = JSON.parse(init.body); sent.push(body); return respond(body); };
  return { sent, claude: connect('test-key', { fetch, maxRetries: 0 }) };
}
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const old = { id: 'm1', text: 'I live in Napier.', day: '2026-01-01', replacedBy: null };

test('streams a reply and keeps this session as history', async () => {
  const { sent, claude } = fake(() => new Response(sse('You live in Napier.'), { headers: { 'content-type': 'text/event-stream' } }));
  const history = [], seen = [];
  const text = await claude.reply({ history, message: 'Where do I live?', memories: [old], day: '2026-02-01' }, t => seen.push(t));
  assert.equal(text, 'You live in Napier.');
  assert.equal(seen.at(-1), text);
  assert.match(sent[0].messages[0].content, /\[m1\] I live in Napier\. \(said 1 Jan 2026\)/);
  await claude.reply({ history, message: 'Thanks', memories: [], day: '2026-02-01' }, () => {});
  assert.deepEqual(sent[1].messages.map(m => m.role), ['user', 'assistant', 'user']);
  assert.deepEqual(sent[1].messages[0], sent[0].messages[0]);
});

test('reads facts, and ignores ids it was not shown', async () => {
  const { sent, claude } = fake(() => json(message(JSON.stringify({ facts: [{ text: 'I live in Nelson.', replaces: ['m1', 'm99'] }] }))));
  const facts = await claude.readFacts({ message: 'I moved to Nelson', existing: [old], day: '2026-02-01' });
  assert.deepEqual(facts, [{ text: 'I live in Nelson.', replaces: ['m1'] }]);
  assert.equal(sent[0].output_config.format.type, 'json_schema');
});

test('saves nothing when the output is unusable', async () => {
  const { claude } = fake(() => json(message('{"facts": []}', 'max_tokens')));
  await assert.rejects(claude.readFacts({ message: 'x', existing: [], day: '2026-02-01' }), /nothing was saved/);
});

test('explains a wrong key', async () => {
  const { claude } = fake(() => json({ type: 'error', error: { type: 'authentication_error', message: 'invalid x-api-key' } }, 401));
  await assert.rejects(claude.readFacts({ message: 'x', existing: [], day: '2026-02-01' }), e => explain(e) === 'Anthropic did not accept that API key.');
});
