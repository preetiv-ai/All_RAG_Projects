import test from 'node:test';
import assert from 'node:assert/strict';
import { eventDay, dateRange, daysBetween } from '../dates.js';

for (const [text, said, want] of [
  ['My physio appointment has been pushed back to 10 March', '2026-03-08', '2026-03-10'],
  ['The deadline is now 6 July', '2026-04-25', '2026-07-06'],
  ['The flight was moved to 6 July', '2026-04-25', '2026-07-06'],
  ['I started on 1 June', '2026-06-15', '2026-06-01'],
  ['I moved to Raglan on 3 May', '2026-05-11', '2026-05-03'],
  ['We opened last Friday', '2026-05-04', '2026-05-01'],
  ['I passed on Tuesday', '2026-04-10', '2026-04-07'],
  ['The flight is on Tuesday', '2026-04-10', '2026-04-14'],
  ['I leave in three weeks', '2026-08-15', '2026-09-05'],
  ['I started a month ago', '2026-03-31', '2026-02-28'],
  ['It is due 3 November 2026', '2026-01-01', '2026-11-03'],
  ['It is on 31 February', '2026-01-01', null],
  ['I swim on Thursdays', '2026-01-01', null],
  ['I like cheese', '2026-01-01', null],
]) test(text, () => assert.equal(eventDay(text, said), want));

test('ranges named in a question', () => {
  assert.deepEqual(dateRange('What did I do last week?', '2026-06-17'), ['2026-06-08', '2026-06-14']);
  assert.deepEqual(dateRange('What did I say in March?', '2026-02-01'), ['2025-03-01', '2025-03-31']);
  assert.equal(dateRange('What is my name?', '2026-02-01'), null);
});
test('days between crosses daylight saving', () => assert.equal(daysBetween('2026-04-04', '2026-04-06'), 2));
