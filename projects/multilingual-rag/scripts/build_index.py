"""Embed every passage, and every sentence for quoting, and store the vectors as int8.   python build_index.py"""
import json, os, re
import numpy as np
from embedder import Embedder

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
docs = json.load(open(f"{root}/data/corpus.json", encoding="utf8"))
embed = Embedder(f"{root}/model")

def save(texts, name):
    v = embed(texts, "passage")
    np.clip(np.round(v * 127), -127, 127).astype(np.int8).tofile(f"{root}/data/{name}")

def split(text):
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[\"'“‘(A-ZĀĒĪŌŪ])", text):
        out.append((start, m.start())); start = m.end()
    out.append((start, len(text)))
    return [(a, b) for a, b in out if b - a > 12]

sents = [(i, a, b) for i, d in enumerate(docs) for a, b in split(d["text"])]
save([f"{d['title']}. {d['text']}" for d in docs], "vectors.bin")
# The title goes in front so that "It cannot fly" still says which bird it is about.
save([f"{docs[i]['title']}. {docs[i]['text'][a:b]}" for i, a, b in sents], "sentence_vectors.bin")
json.dump(sents, open(f"{root}/data/sentences.json", "w"), separators=(",", ":"))
print(len(docs), "passages and", len(sents), "sentences indexed")
