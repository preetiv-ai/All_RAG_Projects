"""Search over one corpus, built from GraphRAG's BM25, embeddings and rank fusion."""
import json
from dataclasses import dataclass
from pathlib import Path

from graphrag.retrieve import BM25, Dense, Hybrid, top

DATA = Path(__file__).resolve().parent.parent / "data" / "multihop"


@dataclass(frozen=True)
class Passage:
    id: int
    title: str
    text: str


def load_corpus(path: Path = DATA / "corpus.json") -> list[Passage]:
    return [Passage(**row) for row in json.loads(Path(path).read_text(encoding="utf-8"))]


class Retriever:
    """mode: "bm25" needs no model download. "hybrid" fuses the BM25 and embedding rankings."""

    def __init__(self, passages: list[Passage], mode: str = "hybrid"):
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown retrieval mode: {mode}")
        self.passages = passages
        chunks = [{"title": p.title, "heading": "", "text": p.text} for p in passages]
        self.engine = BM25(chunks) if mode != "dense" else None
        if mode != "bm25":
            from graphrag.embed import Embedder, corpus_vectors

            embedder = Embedder()
            dense = Dense(corpus_vectors(chunks, DATA, embedder), embedder)
            self.engine = Hybrid(self.engine, dense) if self.engine else dense

    def search(self, query: str, k: int = 5, exclude: set[int] = frozenset()) -> list[Passage]:
        ranked = top(self.engine.scores(query), k + len(exclude))
        return [self.passages[i] for i in ranked if self.passages[i].id not in exclude][:k]
