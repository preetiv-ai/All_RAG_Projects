"""Hybrid retrieval: BM25 and dense embeddings, merged with reciprocal rank fusion."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .document import Chunk

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.k1, self.b, self.mean = k1, b, self.lengths.mean()
        df = Counter(w for d in self.docs for w in d)
        total = len(texts)
        self.idf = {w: math.log(1 + (total - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.mean)
        for word in set(tokenize(query)) & self.idf.keys():
            tf = np.array([d[word] for d in self.docs], dtype=float)
            out += self.idf[word] * tf * (self.k1 + 1) / (tf + norm)
        return out


def fuse(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion. Each ranking lists chunk indexes, best first."""
    scores = np.zeros(len(rankings[0]))
    for ranking in rankings:
        scores[ranking] += 1.0 / (k + 1 + np.arange(len(ranking)))
    return np.argsort(-scores, kind="stable")


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        from fastembed import TextEmbedding

        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.bm25 = BM25(texts)
        self.model = TextEmbedding(EMBED_MODEL)
        self.vectors = self._unit(np.array(list(self.model.embed(texts))))

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        q = self._unit(np.array(list(self.model.embed([QUERY_PREFIX + query])))[0])
        dense = np.argsort(-(self.vectors @ q), kind="stable")
        sparse = np.argsort(-self.bm25.scores(query), kind="stable")
        return [self.chunks[i] for i in fuse([dense, sparse])[:k]]
