// What a JavaScript backend gets. The counterpart of hub/sdk.py.
import { mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

export const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
export const DATA = process.env.HUB_DATA || path.join(ROOT, 'data');
export const project = (...parts) => path.join(ROOT, 'projects', ...parts);
export const readJSON = (file) => JSON.parse(readFileSync(file, 'utf8'));
export function dataDir(name) { const dir = path.join(DATA, name); mkdirSync(dir, { recursive: true }); return dir; }

export class UserError extends Error {}
export function required(inputs, name, message) {
  const text = String(inputs[name] ?? '').trim();
  if (!text) throw new UserError(message);
  return text;
}
export const fileBytes = (value) => (value ? { name: path.basename(value.name), bytes: Buffer.from(value.data, 'base64') } : null);
export const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; };

let library;
/** Transformers.js, with its model downloads kept in the data folder. */
export async function transformers() {
  if (!library) {
    library = await import('@huggingface/transformers');
    library.env.cacheDir = dataDir('models');
  }
  return library;
}

export function makeContext(request, send) {
  return {
    writer: request.writer ?? 'none',
    local: request.local ?? {},
    history: request.history ?? [],
    claudeKey: process.env.ANTHROPIC_API_KEY,
    status: (text) => send({ event: 'status', text }),
    delta: (text) => send({ event: 'delta', text }),
    async localChat(system, user, maxTokens = 500) {
      const { url, model } = this.local;
      let response;
      try {
        response = await fetch(`${url}/v1/chat/completions`, {
          method: 'POST', headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ model, temperature: 0, max_tokens: maxTokens, messages: [{ role: 'system', content: system }, { role: 'user', content: /qwen3/i.test(model) ? `${user} /no_think` : user }] }),
        });
      } catch { throw new UserError(`Could not reach the local model at ${url}.`); }
      if (!response.ok) throw new UserError(`The local model answered with an error: ${(await response.text()).slice(0, 300)}`);
      return (await response.json()).choices[0].message.content.split('</think>').at(-1).trim();
    },
  };
}
