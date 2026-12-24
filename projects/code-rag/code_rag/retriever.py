"""Find the chunks that answer a question.

Three searches run and their rankings are merged:

1. symbol   the question names a function ("explain url_for"): look it up.
2. BM25     keyword match, good when the question shares words with the code.
3. dense    embedding match, good when it does not ("log in" vs "session").
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .chunker import Chunk
from .text import STOP, tokenize

K1, B = 1.2, 0.6
RRF_K = 20
SYMBOL_WEIGHT, BM25_WEIGHT, DENSE_WEIGHT = 3.0, 0.35, 1.0
NAME_WEIGHT, DOC_WEIGHT = 4, 2  # a match in the name counts for more than in the body
# Below this similarity the question is probably not about this codebase.
# Chosen on the dev questions in eval/questions.json, then checked on the test ones.
MIN_SIMILARITY = 0.62

_IDENT = re.compile(r"`([^`]+)`|([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|[A-Za-z_]\w*)(\(\))?")


@dataclass
class Result:
    query: str
    hits: list[tuple[Chunk, float]]
    symbols: list[str] = field(default_factory=list)  # identifiers found in the query
    unknown: list[str] = field(default_factory=list)  # identifiers that do not exist
    similarity: float = 0.0
    answerable: bool = True


class Retriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder=None) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.by_id = {c.id: c for c in chunks}
        self.names: dict[str, list[int]] = defaultdict(list)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = np.zeros(len(chunks))
        for i, c in enumerate(chunks):
            parts = c.qualname.lower().split(".")
            for j in range(len(parts)):  # "flask.url_for" and "url_for"
                self.names[".".join(parts[j:])].append(i)
            counts = Counter(tokenize(c.code))
            for t in tokenize(c.qualname):
                counts[t] += NAME_WEIGHT
            for t in tokenize(c.doc):
                counts[t] += DOC_WEIGHT
            self.lengths[i] = sum(counts.values())
            for t, n in counts.items():
                self.postings[t].append((i, n))
        self.avg = self.lengths.mean()

    # --- the three searches -------------------------------------------------

    def symbol(self, query: str) -> tuple[list[int], list[str], list[str]]:
        """Chunks whose name appears in the query, plus names found and not found."""
        found, hits, unknown = [], [], []
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOP]
        for quoted, bare, parens in _IDENT.findall(query):
            raw = (quoted or bare).removesuffix("()")
            looks_like_code = bool(
                quoted or parens or "_" in raw or "." in raw or re.search(r"[a-z][A-Z]", raw)
            )
            # "explain jsonify": one meaningful word, so treat it as a name.
            alone = len(words) == 1 and raw.lower() == words[0]
            if not (looks_like_code or alone):
                continue
            match = self.names.get(raw.lower(), [])
            if match:
                found.append(raw)
                hits += [i for i in match if i not in hits]
            elif looks_like_code:
                unknown.append(raw)
        # Classes and public functions first, then the longer definition.
        hits.sort(key=lambda i: (self.chunks[i].kind != "class", -len(self.chunks[i].code)))
        return hits, found, unknown

    def bm25(self, query: str) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        n = len(self.chunks)
        for t in dict.fromkeys(tokenize(query)):
            posting = self.postings.get(t, [])
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = K1 * (1 - B + B * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (K1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

    def dense(self, query: str) -> list[tuple[int, float]]:
        sims = self.vectors @ self.embedder.query(query)
        order = np.argsort(-sims, kind="stable")
        return [(int(i), float(sims[i])) for i in order]

    # --- merging ------------------------------------------------------------

    def search(self, query: str, k: int = 5, mode: str = "hybrid", pool: int = 30) -> Result:
        symbols, found, unknown = self.symbol(query)
        lists: list[tuple[float, list[int]]] = []
        similarity = 0.0
        if mode in ("hybrid", "symbol+bm25"):
            lists.append((SYMBOL_WEIGHT, symbols))
        if mode in ("hybrid", "bm25", "symbol+bm25"):
            lists.append((BM25_WEIGHT, [i for i, _ in self.bm25(query)[:pool]]))
        if mode in ("hybrid", "dense"):
            ranked = self.dense(query)
            similarity = ranked[0][1]
            lists.append((DENSE_WEIGHT, [i for i, _ in ranked[:pool]]))

        # Reciprocal rank fusion: add 1/(K + rank) from each list. It uses ranks
        # because BM25 scores and cosine similarities are on different scales.
        fused: dict[int, float] = defaultdict(float)
        for weight, ranking in lists:
            for rank, i in enumerate(ranking):
                fused[i] += weight / (RRF_K + rank + 1)
        top = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]

        answerable = bool(top) and (
            bool(found) or (not unknown and (mode != "hybrid" or similarity >= MIN_SIMILARITY))
        )
        return Result(
            query, [(self.chunks[i], s) for i, s in top], found, unknown, similarity, answerable
        )

    def neighbours(self, result: Result, limit: int = 6) -> list[Chunk]:
        """Functions one call away from the top hit.

        To explain a function you often need what it calls, even though those
        functions may share no words with the question.
        """
        if not result.hits:
            return []
        have = {c.id for c, _ in result.hits}
        top = result.hits[0][0]
        near = [i for i in dict.fromkeys(top.calls + top.callers) if i not in have]
        return [self.by_id[i] for i in near[:limit]]
