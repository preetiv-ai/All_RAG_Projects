// Turns text into vectors with all-MiniLM-L6-v2 (8-bit), in the browser or in Node.

const MAX_TOKENS = 256; // the length this model was trained for

export function makeEmbedder(ort, tokenizer, session) {
  async function batch(texts) {
    const ids = texts.map(t => {
      const all = tokenizer.encode(t).ids;
      return all.length > MAX_TOKENS ? [...all.slice(0, MAX_TOKENS - 1), all.at(-1)] : all;
    });
    const width = Math.max(...ids.map(x => x.length));
    const size = texts.length * width;
    const input = new BigInt64Array(size), mask = new BigInt64Array(size);
    ids.forEach((row, r) => row.forEach((id, c) => {
      input[r * width + c] = BigInt(id);
      mask[r * width + c] = 1n;
    }));
    const tensor = data => new ort.Tensor('int64', data, [texts.length, width]);
    const { last_hidden_state: out } = await session.run({
      input_ids: tensor(input), attention_mask: tensor(mask), token_type_ids: tensor(new BigInt64Array(size)),
    });
    const dim = out.dims[2];
    // Mean of the token vectors, scaled to length 1, so a dot product is the cosine similarity.
    return ids.map((row, r) => {
      const v = new Float32Array(dim);
      for (let c = 0; c < row.length; c++) {
        const at = (r * width + c) * dim;
        for (let d = 0; d < dim; d++) v[d] += out.data[at + d];
      }
      const norm = Math.hypot(...v);
      return v.map(x => x / norm);
    });
  }

  // ONNX Runtime runs one request at a time, so calls wait their turn.
  let queue = Promise.resolve();
  return texts => {
    const run = queue.then(async () => {
      const out = [];
      for (let i = 0; i < texts.length; i += 16) out.push(...await batch(texts.slice(i, i + 16)));
      return out;
    });
    queue = run.catch(() => {});
    return run;
  };
}

// Vectors are saved as 8-bit numbers in base64: about 0.5 KB each instead of 1.5 KB.
export function packVector(v) {
  return btoa(String.fromCharCode(...Uint8Array.from(v, x => Math.round(x * 127) & 255)));
}
export function unpackVector(s) {
  const v = Float32Array.from(atob(s), c => (c.charCodeAt(0) << 24) >> 24);
  const norm = Math.hypot(...v) || 1;
  return v.map(x => x / norm);
}
