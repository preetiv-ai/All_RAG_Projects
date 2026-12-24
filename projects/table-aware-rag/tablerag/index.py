"""Chunks and retrieval for both arms: plain text (baseline) and table-aware."""
from __future__ import annotations

import json
from pathlib import Path

from .extract import extract_pdf
from .text import BM25


def flat(path):
    return path.replace(" > ", " ")


def row_text(t, r):
    """One table row as a sentence that carries its own headers."""
    label = f"{flat(r['group'])}: {r['label']}" if r["group"] else r["label"]
    pairs = "; ".join(f"{flat(h)} = {v}" if h else v for h, v in zip(t["headers"][1:], r["values"]) if v)
    return f"{label} | {pairs}"


def window(text, size=180, step=140):
    w = text.split()
    return [" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - (size - step)), step)] if w else []


def build(corpus, docs=None):
    from multiprocessing import Pool
    paths = sorted(Path(corpus).glob("*.pdf"))
    if docs:
        paths = [p for p in paths if p.stem in docs]
    with Pool() as pool:
        res = pool.starmap(extract_pdf, [(str(p), p.stem) for p in paths], chunksize=1)
    plain, table, tables = [], [], []
    for r in res:
        for i, page in enumerate(r["raw"], 1):
            plain += [{"doc": r["doc"], "page": i, "text": c} for c in window(page)]
        for i, page in enumerate(r["prose"], 1):
            table += [{"doc": r["doc"], "page": i, "text": c} for c in window(page)]
        for t in r["tables"]:
            d = t.to_dict()
            d["bbox"] = [round(v, 1) for v in d["bbox"]]
            if not d["rows"]:
                continue
            tables.append(d)
            for k, row in enumerate(d["rows"]):
                table.append({"doc": r["doc"], "page": t.page, "table": len(tables) - 1, "row": k,
                              "text": f"{d['caption']} | {row_text(d, row)}"})
    return {"plain": plain, "chunks": table, "tables": tables}


class Embedder:
    """all-MiniLM-L6-v2 through onnxruntime, downloaded once from Hugging Face."""
    URL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/"

    def __init__(self, folder="models/minilm"):
        import urllib.request
        import onnxruntime as ort
        from tokenizers import Tokenizer
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, src in (("tokenizer.json", "tokenizer.json"), ("model.onnx", "onnx/model.onnx")):
            if not (folder / name).exists():
                urllib.request.urlretrieve(self.URL + src, folder / name)
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")   # leave the CPU to the LLM
        self.net = ort.InferenceSession(str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.cache = folder

    def corpus(self, texts):
        """Embed once per corpus and keep the vectors on disk."""
        import hashlib
        import numpy as np
        f = self.cache / f"vectors-{hashlib.sha1(chr(10).join(texts).encode()).hexdigest()[:12]}.npy"
        if not f.exists():
            np.save(f, self(texts))
        return np.load(f)

    def __call__(self, texts, batch=64):
        import numpy as np
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), dtype="float32")
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            enc = self.tok.encode_batch([texts[i] for i in ids])
            x = np.array([e.ids for e in enc], dtype="int64")
            m = np.array([e.attention_mask for e in enc], dtype="int64")
            h = self.net.run(None, {"input_ids": x, "attention_mask": m, "token_type_ids": np.zeros_like(x)})[0]
            v = (h * m[..., None]).sum(1) / m.sum(1, keepdims=True)
            out[ids] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out


class Searcher:
    def __init__(self, chunks, embedder=None, vectors=None):
        self.chunks = chunks
        self.bm25 = BM25([c["text"] for c in chunks])
        self.embedder = embedder
        self.vec = vectors if vectors is not None else (embedder.corpus([c["text"] for c in chunks]) if embedder else None)

    def rank(self, query, k=30):
        """BM25 alone, or BM25 and vectors joined by reciprocal rank fusion."""
        lists = [self.bm25.rank(query, 50)]
        if self.embedder:
            sim = self.vec @ self.embedder([query])[0]
            lists.append([int(i) for i in sim.argsort()[::-1][:50]])
        score = {}
        for l in lists:
            for r, i in enumerate(l):
                score[i] = score.get(i, 0) + 1 / (30 + r)
        return sorted(score, key=lambda i: (-score[i], i))[:k]


def save(ix, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(ix, ensure_ascii=False))


def load(path):
    return json.loads(Path(path).read_text())
