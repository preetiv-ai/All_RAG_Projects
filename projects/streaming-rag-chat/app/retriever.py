"""Heading-aware chunking and BM25 search, with no dependencies.

web/rag.js is a line-by-line port of the search part, used by the static demo.
tests/test_parity.py checks that both give the same results.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

K1 = 1.5
B = 0.75
MAX_WORDS = 220
# Share of the question's word weight that the best passage must contain.
# Below this, the question is treated as not covered by the documents.
MIN_COVERAGE = 0.3

STOPWORDS = frozenset(
    "a about after all an and any are as at be been before but by can could did do does for from "
    "get give had has have how i if in into is it its just like make me my need not of on or our "
    "please say should show so some tell than that the their them then there these they thing this "
    "those to up us use used using want was we were what when where which who why will with work "
    "would you your explain mean between difference vs big good best many much".split()
)
FOLLOW_UP = re.compile(r"\b(it|its|that|this|they|them|those|these|one|more|else)\b", re.I)


@dataclass(frozen=True)
class Chunk:
    title: str
    section: str
    text: str


def stem(word: str) -> str:
    """Trim common endings so that 'chunks' and 'chunking' both match 'chunk'."""
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4 and not word.endswith("ss"):
            word = word[: -len(ending)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def chunk_document(name: str, text: str) -> list[Chunk]:
    """Split on headings first, then on paragraphs when a section is long."""
    title, section, chunks, paragraphs = name, "", [], []

    def flush() -> None:
        group: list[str] = []
        for paragraph in paragraphs:
            if group and sum(len(p.split()) for p in [*group, paragraph]) > MAX_WORDS:
                chunks.append(Chunk(title, section, "\n\n".join(group)))
                group = []
            group.append(paragraph)
        if group:
            chunks.append(Chunk(title, section, "\n\n".join(group)))
        paragraphs.clear()

    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.strip().split("\n")
        while lines and (heading := re.match(r"(#{1,6})\s+(.+)", lines[0])):
            flush()
            if len(heading[1]) == 1:
                title, section = heading[2].strip(), ""
            else:
                section = heading[2].strip()
            lines.pop(0)
        if body := "\n".join(lines).strip():
            paragraphs.append(body)
    flush()
    return chunks


def load_chunks(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            chunks += chunk_document(path.stem, path.read_text(encoding="utf-8"))
    return chunks


def search_query(question: str, history: list[str]) -> str:
    """Add the previous question when this one can't be searched alone ("why is that?")."""
    if history and (FOLLOW_UP.search(question) or len(tokenize(question)) < 2):
        return f"{history[-1]} {question}"
    return question


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.counts = [Counter(tokenize(f"{c.title} {c.section} {c.text}")) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(chunks) if chunks else 0
        self.document_frequency = Counter(term for c in self.counts for term in c)

    def idf(self, term: str) -> float:
        n = self.document_frequency[term]
        return math.log(1 + (len(self.chunks) - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        terms = list(dict.fromkeys(tokenize(query)))
        weight = sum(self.idf(t) for t in terms)
        results = []
        for i, counts in enumerate(self.counts):
            score = 0.0
            for term in terms:
                if tf := counts[term]:
                    norm = 1 - B + B * self.lengths[i] / self.average
                    score += self.idf(term) * tf * (K1 + 1) / (tf + K1 * norm)
            if score:
                results.append((score, i))
        results.sort(key=lambda r: (-r[0], r[1]))
        if not results:
            return []
        best = self.counts[results[0][1]]
        if sum(self.idf(t) for t in terms if t in best) / weight < MIN_COVERAGE:
            return []
        return [(self.chunks[i], score) for score, i in results[:k]]
