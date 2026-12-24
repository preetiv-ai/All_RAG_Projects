// The two search models, run inside the visitor's browser.
const LIB = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

export async function loadModels(onProgress = () => {}) {
  const { pipeline, AutoTokenizer, AutoModelForSequenceClassification } = await import(LIB);
  const files = {};
  const progress_callback = (p) => {
    if (p.status !== "progress") return;
    files[p.name + p.file] = p.loaded;
    onProgress(Object.values(files).reduce((a, b) => a + b, 0) / 1e6);
  };
  const opts = { dtype: "q8", progress_callback };
  const rerankerName = "Xenova/ms-marco-MiniLM-L-6-v2";
  const [embedder, tokenizer, reranker] = await Promise.all([
    pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", opts),
    AutoTokenizer.from_pretrained(rerankerName),
    AutoModelForSequenceClassification.from_pretrained(rerankerName, opts),
  ]);
  return {
    embed: async (q) => (await embedder(q, { pooling: "mean", normalize: true })).data,
    score: async (q, texts) => {
      const input = tokenizer(texts.map(() => q), { text_pair: texts, padding: true, truncation: true, max_length: 512 });
      const { logits } = await reranker(input);
      return Array.from(logits.data);
    },
  };
}
