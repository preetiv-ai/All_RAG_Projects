"""A small RAG pipeline with the detector on the end. Swap in your own retriever or generator."""

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from .detector import HallucinationDetector, Report
from .text import content_words

PROMPT = """Answer the question using only the passages. If they don't contain the answer, say so.
Write plain sentences, and don't refer to the passages by number.

{passages}

Question: {question}"""


class BM25Retriever:
    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.counts = [Counter(content_words(p)) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / max(len(passages), 1) or 1
        self.document_frequency = Counter(w for c in self.counts for w in c)

    def __call__(self, question: str, k: int = 3) -> list[str]:
        words = set(content_words(question))
        scores = [sum(self._weight(w, i) for w in words) for i in range(len(self.passages))]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.passages[i] for i in order[:k] if scores[i] > 0]

    def _weight(self, word: str, i: int) -> float:
        tf = self.counts[i][word]
        df = self.document_frequency[word]
        idf = math.log(1 + (len(self.passages) - df + 0.5) / (df + 0.5))
        return idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average))


def claude_generator(model: str = "claude-opus-5-6") -> Callable[[str, list[str]], str]:
    """Writes answers with Claude. Needs `pip install anthropic` and credentials."""
    import anthropic

    client = anthropic.Anthropic()

    def generate(question: str, passages: list[str]) -> str:
        numbered = "\n\n".join(f"Passage {i}: {p}" for i, p in enumerate(passages, 1))
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": PROMPT.format(passages=numbered, question=question)}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined to answer this question.")
        return "".join(block.text for block in response.content if block.type == "text")

    return generate


@dataclass
class CheckedAnswer:
    question: str
    passages: list[str]
    report: Report


class CheckedRAG:
    """retrieve -> generate -> check. `generate` is any function (question, passages) -> answer."""

    def __init__(self, passages: list[str], generate, detector: HallucinationDetector | None = None, retrieve=None):
        self.retrieve = retrieve or BM25Retriever(passages)
        self.generate = generate
        self.detector = detector or HallucinationDetector()

    def ask(self, question: str) -> CheckedAnswer:
        passages = self.retrieve(question)
        return CheckedAnswer(question, passages, self.detector.check(self.generate(question, passages), passages))
