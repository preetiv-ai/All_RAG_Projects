"""The five retrieval strategies, set up the same way for every test set.

Nothing here is tuned: the settings are the usual defaults, so no test set has an advantage.
"""
import numpy as np

EMBEDDER = "BAAI/bge-small-en-v1.5"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
POOL = 25   # how many candidates the reranker reorders
DEPTH = 10  # how many results are kept
NAMES = {
    "keyword": "Keyword",
    "meaning": "Meaning",
    "hybrid": "Hybrid",
    "keyword_rerank": "Keyword + reranker",
    "hybrid_rerank": "Hybrid + reranker",
}


def fuse(*rankings, k=60):
    """Reciprocal rank fusion: a passage scores 1/(k + rank) in each list it appears in."""
    score = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            score[i] = score.get(i, 0) + 1 / (k + rank)
    return sorted(score, key=score.get, reverse=True)


class Models:
    def __init__(self):
        from fastembed import TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.embedder, self.reranker = TextEmbedding(EMBEDDER), TextCrossEncoder(RERANKER)


class Searcher:
    """All five strategies over one set of passages."""

    def __init__(self, passages, models):
        import bm25s
        import Stemmer
        self.bm25s, self.stemmer, self.models = bm25s, Stemmer.Stemmer("english"), models
        self.texts = [f"{p['title']}\n{p['text']}" for p in passages]
        self.index = bm25s.BM25()
        self.index.index(self._tokens(self.texts), show_progress=False)
        self.vectors = np.array(list(models.embedder.passage_embed(self.texts, batch_size=16)))

    def _tokens(self, texts):
        return self.bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False)

    def keyword(self, question):
        found, scores = self.index.retrieve(self._tokens([question]), k=min(POOL, len(self.texts)), show_progress=False)
        return [int(i) for i, s in zip(found[0], scores[0]) if s > 0]

    def meaning(self, question):
        vector = next(iter(self.models.embedder.query_embed(question)))
        return [int(i) for i in np.argsort(-(self.vectors @ vector), kind="stable")[:POOL]]

    def hybrid(self, question):
        return fuse(self.keyword(question), self.meaning(question))[:POOL]

    def rerank(self, question, ids):
        if not ids:
            return []
        scores = np.array(list(self.models.reranker.rerank(question, [self.texts[i] for i in ids], batch_size=8)))
        return [ids[i] for i in np.argsort(-scores, kind="stable")]

    def keyword_rerank(self, question):
        return self.rerank(question, self.keyword(question))

    def hybrid_rerank(self, question):
        return self.rerank(question, self.hybrid(question))
