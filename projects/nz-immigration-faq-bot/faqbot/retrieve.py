"""Hybrid retrieval: BM25 and ChromaDB, fused by rank, then a cross-encoder."""
import json
import re

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from rank_bm25 import BM25Okapi

from .chunk import search_text
from .index import DB, NAME, WEB

STOP = set("a an and are as at be by can do does for from how i if in is it me my of on or the to what when which who will with you your".split())
EXPAND = json.loads((WEB.parent / "rules.json").read_text())["expand"]
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


def tokens(s):
    out = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w not in STOP:
            out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def expand(q):
    """Swap everyday words for the ones the law uses."""
    for word, full in EXPAND.items():
        q = re.sub(rf"\b{word}\b", full, q, flags=re.I)
    return q


def fuse(*rankings, k=60):
    """Reciprocal rank fusion."""
    score = {}
    for r in rankings:
        for rank, i in enumerate(r):
            score[i] = score.get(i, 0) + 1 / (k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


class Retriever:
    def __init__(self, rerank=True):
        self.chunks = json.loads(WEB.read_text())["chunks"]
        self.bm25 = BM25Okapi([tokens(search_text(c)) for c in self.chunks])
        self.col = chromadb.PersistentClient(str(DB)).get_collection(
            NAME, embedding_function=DefaultEmbeddingFunction()
        )
        self.reranker = None
        if rerank:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self.reranker = TextCrossEncoder(RERANKER)

    def keyword(self, q, n=25):
        s = self.bm25.get_scores(tokens(q))
        return [i for i in sorted(range(len(s)), key=lambda i: -s[i])[:n] if s[i] > 0]

    def dense(self, q, n=25):
        return [int(i) for i in self.col.query(query_texts=[q], n_results=min(n, len(self.chunks)))["ids"][0]]

    def hybrid(self, q, n=25):
        return fuse(self.keyword(q), self.dense(q))[:n]

    def reranked(self, q, n=25):
        ids = self.hybrid(q, n)
        s = list(self.reranker.rerank(q, [search_text(self.chunks[i]) for i in ids]))
        order = sorted(range(len(ids)), key=lambda j: -s[j])
        return [(ids[j], float(s[j])) for j in order]

    def search(self, q, k=6):
        """Best passages, each with its cross-encoder score."""
        q = expand(q)
        return [{**self.chunks[i], "text": self.with_lead(i), "score": s} for i, s in self.reranked(q)[:k]]

    def with_lead(self, i):
        """A later part of a split section comes with the part before it, so
        that an opening line such as "unless" is not lost."""
        c, prev = self.chunks[i], self.chunks[i - 1] if i else None
        name = c["heading"].removesuffix(" (continued)")
        if prev and name != c["heading"] and prev["url"] == c["url"] and prev["heading"].removesuffix(" (continued)") == name:
            return prev["text"] + "\n" + c["text"]
        return c["text"]
