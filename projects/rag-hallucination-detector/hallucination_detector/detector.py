"""The post-hoc layer: give it an answer and the retrieved passages, get back the sentences they don't support."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .nli import CONTRADICTION, ENTAILMENT, NLIModel
from .text import clean_claim, is_meta, lexical_features, rank_evidence, split_sentences

WEIGHTS = Path(__file__).with_name("weights.json")
EVIDENCE_SENTENCES = 3
LOG_FLOOR = -12.0
WRONG_NUMBER_SCORE = 0.5


@dataclass
class SentenceCheck:
    text: str
    start: int
    end: int
    score: float  # 0 = supported, 1 = unsupported
    verdict: str  # "supported", "unsupported", "contradicted" or "no_claim"
    evidence: list[dict]
    missing: dict[str, float]
    entailment: float | None
    contradiction: float | None

    @property
    def flagged(self) -> bool:
        return self.verdict in ("unsupported", "contradicted")


@dataclass
class Report:
    answer: str
    sentences: list[SentenceCheck]
    score: float  # the least supported sentence's score

    @property
    def flagged(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.flagged]

    @property
    def has_hallucination(self) -> bool:
        return bool(self.flagged)

    def supported_answer(self) -> str:
        """The answer with flagged sentences cut out and everything else untouched."""
        parts, position = [], 0
        for sentence in self.flagged:
            parts.append(self.answer[position : sentence.start])
            position = sentence.end
        parts.append(self.answer[position:])
        return "".join(parts).strip()

    def to_dict(self) -> dict:
        return asdict(self) | {"has_hallucination": self.has_hallucination}


def evidence_text(claim: str, passages: list[str]) -> tuple[str, list[dict]]:
    ranked = rank_evidence(claim, passages, EVIDENCE_SENTENCES)
    return " ".join(text for _, text in ranked), [{"passage": i, "text": t} for i, t in ranked]


def feature_row(lexical: dict[str, float], log_probs) -> dict[str, float]:
    row = dict(lexical)
    if log_probs is not None:
        row["log_entailment"] = max(LOG_FLOOR, float(log_probs[ENTAILMENT]))
        row["log_contradiction"] = max(LOG_FLOOR, float(log_probs[CONTRADICTION]))
    return row


def combine(row: dict[str, float], head: dict) -> float:
    z = head["bias"] + sum(weight * row[name] for name, weight in head["weights"].items())
    score = 1 / (1 + math.exp(-z))
    return with_number_rule(score, row) if "missing_numbers" in head["weights"] else score


def with_number_rule(score: float, row: dict[str, float]) -> float:
    """A figure that is in no passage is worth a look even when the rest of the sentence matches word for word."""
    entailed = row.get("log_entailment", LOG_FLOOR) > math.log(0.5)
    return max(score, WRONG_NUMBER_SCORE) if row["missing_numbers"] > 0 and not entailed else score


class HallucinationDetector:
    """
    mode="full" uses wording plus the NLI model. mode="lexical" uses wording only: instant, no download, less accurate.
    threshold overrides the tuned cut-off: lower catches more and raises more false alarms.
    """

    def __init__(self, mode: str = "full", threshold: float | None = None, nli: NLIModel | None = None):
        self.head = json.loads(WEIGHTS.read_text())[mode]
        self.threshold = self.head["threshold"] if threshold is None else threshold
        self.nli = (nli or NLIModel()) if mode == "full" else None

    def check(self, answer: str, passages: list[str]) -> Report:
        spans = split_sentences(answer)
        context = "\n".join(passages)
        claims = [clean_claim(s.text) for s in spans]
        evidence = [evidence_text(c, passages) for c in claims]
        if self.nli and spans:
            log_probs = self.nli.predict([(text, claim) for (text, _), claim in zip(evidence, claims)])
        else:
            log_probs = [None] * len(spans)

        checks = []
        for span, (_, quotes), probs in zip(spans, evidence, log_probs):
            lexical = lexical_features(span.text, context)
            score = 0.0 if is_meta(span.text) else combine(feature_row(lexical, probs), self.head)
            contradiction = None if probs is None else float(np.exp(probs[CONTRADICTION]))
            if is_meta(span.text):
                verdict = "no_claim"
            elif score < self.threshold:
                verdict = "supported"
            else:
                verdict = "contradicted" if contradiction is not None and contradiction > 0.5 else "unsupported"
            checks.append(
                SentenceCheck(
                    span.text, span.start, span.end, round(score, 4), verdict, quotes,
                    {k: round(v, 4) for k, v in lexical.items() if k.startswith("missing_")},
                    None if probs is None else round(float(np.exp(probs[ENTAILMENT])), 4),
                    None if contradiction is None else round(contradiction, 4),
                )
            )
        return Report(answer, checks, max((c.score for c in checks), default=0.0))
