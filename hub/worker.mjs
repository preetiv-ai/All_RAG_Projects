// Runs one JavaScript backend in its own process: node hub/worker.mjs <backend id>
// Same protocol as hub/worker.py.
import { createInterface } from 'node:readline';
import { UserError, makeContext } from './sdk.mjs';

const backend = process.argv[2];
const write = process.stdout.write.bind(process.stdout);
const send = (event) => write(JSON.stringify(event) + '\n');
process.stdout.write = process.stderr.write.bind(process.stderr); // projects may print

let adapter;
for await (const line of createInterface({ input: process.stdin })) {
  const request = JSON.parse(line);
  const context = makeContext(request, send);
  try {
    if (!adapter) {
      context.status('Starting this tool');
      adapter = await import(new URL(`../backends/${backend}/adapter.mjs`, import.meta.url));
    }
    send({ event: 'result', blocks: await adapter.run(request.inputs, context) });
  } catch (error) {
    if (!(error instanceof UserError)) console.error(error);
    send({ event: 'error', message: error instanceof UserError ? error.message : `${error.name}: ${error.message}` });
  }
}
process.exit(0);
