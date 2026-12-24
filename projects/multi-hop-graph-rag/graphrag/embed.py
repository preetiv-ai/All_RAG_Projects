"""Local sentence embeddings with bge-small-en-v1.5 (ONNX, CPU). Downloads 34 MB on first use."""
import json
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path.home() / ".cache" / "graph-rag"
BASE = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/"
FILES = {"model.onnx": "onnx/model_quantized.onnx", "tokenizer.json": "tokenizer.json"}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self):
        import onnxruntime
        from tokenizers import Padding, Tokenizer, Truncation

        CACHE.mkdir(parents=True, exist_ok=True)
        for name, path in FILES.items():
            if not (CACHE / name).exists():
                tmp = CACHE / (name + ".part")
                urllib.request.urlretrieve(BASE + path, tmp)
                tmp.rename(CACHE / name)
        spec = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        spec.truncation = Truncation(max_length=512)
        spec.padding = Padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer = spec.compile()
        self.session = onnxruntime.InferenceSession(str(CACHE / "model.onnx"), providers=["CPUExecutionProvider"])

    def encode(self, texts, batch=32):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tokenizer.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            cls = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                          "token_type_ids": np.zeros_like(ids)})[0][:, 0]
            cls /= np.linalg.norm(cls, axis=1, keepdims=True)
            for i, v in zip(idx, cls):
                out[i] = v
        return np.array(out, dtype=np.float32)

    def query(self, text):
        return self.encode([QUERY_PREFIX + text])[0]


def corpus_vectors(chunks, data: Path, embedder: Embedder):
    """Embed the corpus once and cache it. The cache is keyed to the corpus text."""
    import hashlib
    path = data / "vectors.npz"
    digest = hashlib.sha256(json.dumps([c["text"] for c in chunks]).encode()).hexdigest()
    if path.exists():
        saved = np.load(path)
        if str(saved["digest"]) == digest:
            return saved["vectors"].astype(np.float32)
    vectors = embedder.encode([f"{c['title']}. {c['heading']}. {c['text']}" for c in chunks])
    np.savez_compressed(path, vectors=vectors.astype(np.float16), digest=digest)
    return vectors
