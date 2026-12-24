"""Keyword (BM25), meaning-based (dense) and combined (hybrid) search over one domain."""
import bm25s
import numpy as np
import Stemmer
from model2vec import StaticModel

from .data import DATA, load_corpus

EMBED_MODEL = "minishlab/potion-retrieval-32M"
METHODS = ("bm25", "dense", "hybrid")


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: a passage scores 1/(k + rank) in each list it appears in."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: -scores[d])


class Retriever:
    def __init__(self, domain: str):
        self.passages = load_corpus(domain)
        texts = [f"{p['title']}\n{p['text']}" for p in self.passages]
        self.stemmer = Stemmer.Stemmer("english")
        self.model = StaticModel.from_pretrained(EMBED_MODEL)

        index = DATA / f"{domain}.bm25"
        if (index / "params.index.json").exists():
            self.bm25 = bm25s.BM25.load(index)
        else:
            self.bm25 = bm25s.BM25()
            self.bm25.index(bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer,
                                           show_progress=False), show_progress=False)
            self.bm25.save(index)

        vectors = DATA / f"{domain}.npy"
        if vectors.exists():
            self.vectors = np.load(vectors)
        else:
            self.vectors = self._embed(texts)
            np.save(vectors, self.vectors)

    def _embed(self, texts):
        v = self.model.encode(texts).astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    def search(self, queries: list[str], depth: int = 50) -> dict[str, list[list[int]]]:
        """Ranked passage positions for each query, under each method."""
        tokens = bm25s.tokenize(queries, stopwords="en", stemmer=self.stemmer,
                                return_ids=False, show_progress=False)
        docs, scores = self.bm25.retrieve(tokens, k=depth, show_progress=False)
        # BM25 pads with zero-score passages when few match. Those are not results.
        bm25 = [[int(d) for d, s in zip(ds, ss) if s > 0] for ds, ss in zip(docs, scores)]

        sims = self._embed(queries) @ self.vectors.T
        top = np.argpartition(-sims, depth, axis=1)[:, :depth]
        dense = [sorted(map(int, row), key=lambda d: -sims[i, d]) for i, row in enumerate(top)]
        return {"bm25": bm25, "dense": dense,
                "hybrid": [rrf([b, d])[:depth] for b, d in zip(bm25, dense)]}
