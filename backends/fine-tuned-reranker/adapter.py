"""Fine-tuned reranker: compares three orderings of the same search results.

The project trains with PyTorch. Here both models run in ONNX format, so the app does not need PyTorch.
"""
import json

import numpy as np
from hub.sdk import MODELS, PROJECTS, UserError, data_dir, required
from reranker.data import bm25_search

BASE = "Xenova/ms-marco-MiniLM-L-6-v2"  # ONNX copy of cross-encoder/ms-marco-MiniLM-L6-v2
CORPUS = "corpus/corpus-00000-of-00001.parquet"
DEPTH = 50
corpus = None


def load_corpus(ctx):
    """57,000 finance answers from FiQA (BeIR), downloaded once."""
    path = data_dir("fine-tuned-reranker") / "corpus.json"
    if not path.exists():
        ctx.status("Downloading 57,000 finance answers, the first time only")
        import pyarrow.parquet as parquet
        from huggingface_hub import hf_hub_download
        rows = parquet.read_table(hf_hub_download("BeIR/fiqa", CORPUS, repo_type="dataset"), columns=["_id", "text"]).to_pylist()
        part = path.with_suffix(".part")
        part.write_text(json.dumps({r["_id"]: " ".join(r["text"].split()) for r in rows if r["text"].strip()}), encoding="utf-8")
        part.replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


class Scorer:
    def __init__(self, path):
        import onnxruntime
        from tokenizers import Tokenizer
        self.net = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(PROJECTS / "fine-tuned-reranker/model/tokenizer.json"))
        self.tokenizer.enable_truncation(256)
        self.tokenizer.enable_padding()

    def __call__(self, question, texts):
        scores = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer.encode_batch([(question, t) for t in texts[start:start + 16]])
            feed = {"input_ids": [e.ids for e in batch], "attention_mask": [e.attention_mask for e in batch],
                    "token_type_ids": [e.type_ids for e in batch]}
            scores.append(self.net.run(None, {k: np.array(v, dtype=np.int64) for k, v in feed.items()})[0][:, 0])
        return np.concatenate(scores)


models = {}


def run(inputs, ctx):
    global corpus
    question = required(inputs, "question", "Type a question first.")
    if corpus is None:
        corpus = load_corpus(ctx)
    if not models:
        ctx.status("Loading the two rerankers")
        from huggingface_hub import hf_hub_download
        models["Off-the-shelf reranker"] = Scorer(hf_hub_download(BASE, "onnx/model_quantized.onnx"))
        models["Fine-tuned reranker"] = Scorer(MODELS / "fine-tuned-reranker-q8.onnx")
    ctx.status("Searching 57,000 answers")
    found = bm25_search(corpus, {"q": question}, DEPTH)["q"]
    if not found:
        raise UserError("Nothing matches those words.")
    ctx.status(f"Reranking the best {len(found)}")
    texts = [corpus[d] for d in found]
    orders = {name: [found[i] for i in (-score(question, texts)).argsort(kind="stable")] for name, score in models.items()}
    place = {d: i for i, d in enumerate(found, 1)}
    lists = [("Fine-tuned reranker", orders["Fine-tuned reranker"], False), ("Off-the-shelf reranker", orders["Off-the-shelf reranker"], True),
             ("Keyword search only", found, True)]
    return [{"type": "sources", "title": name, "closed": closed, "items": [
        {"title": corpus[d][:90].rsplit(" ", 1)[0] + "…", "meta": f"Keyword search had this at number {place[d]}", "text": corpus[d]}
        for d in order[:5]]} for name, order, closed in lists] + [
        {"type": "note", "text": "These are public forum posts, not financial advice."}]
