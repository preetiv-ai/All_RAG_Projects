// Loads the page's own model and runtime in Node, so tests measure what the page runs.
import { readFile } from 'node:fs/promises';
import { ort, Tokenizer } from '../vendor/runtime.js';
import { makeEmbedder } from '../embed.js';

const root = new URL('../', import.meta.url);
const json = async p => JSON.parse(await readFile(new URL(p, root), 'utf8'));

export async function nodeEmbedder() {
  ort.env.wasm.wasmPaths = new URL('vendor/', root).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = await readFile(new URL('vendor/ort-wasm-simd-threaded.wasm', root));
  const session = await ort.InferenceSession.create(await readFile(new URL('model/minilm-l6-q8.onnx', root)));
  return makeEmbedder(ort, new Tokenizer(await json('model/tokenizer.json'), await json('model/tokenizer_config.json')), session);
}
