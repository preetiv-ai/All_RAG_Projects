"""Rule-based grading, so a score can be checked by hand and never depends on another model."""
from __future__ import annotations

import re

from .prompts import NOT_FOUND


def refused(answer: str) -> bool:
    return NOT_FOUND.lower() in answer.lower()


def body(answer: str) -> str:
    """The answer without its section citations, whose numbers must not count as facts."""
    text = re.sub(r"\[[^\]]*\]", " ", answer)
    return re.sub(r"\b(sections?|ss?)\s*\d+[A-Z]*(\(\w+\))*", " ", text, flags=re.I)


def is_correct(question: dict, answer: str) -> bool:
    if question["kind"] == "unanswerable":
        return refused(answer)
    if refused(answer):
        return False
    text = body(answer)
    return (all(re.search(p, text, re.I) for p in question["must"])
            and not any(re.search(p, text, re.I) for p in question["must_not"]))


def cited_sections(answer: str) -> set[str]:
    found: set[str] = set()
    for group in re.findall(r"\[([^\]]*)\]", answer):
        found |= set(re.findall(r"\b(\d+[A-Z]*)\b(?!\))", group))
    return found


def outcome(question: dict, answer: str, finished: bool = True) -> str:
    """correct, wrong (a confident error), or missed (said it was not there when it was).

    An answer that ran into the length limit never reached its conclusion, so it is not correct
    even if the right fact appears somewhere in it.
    """
    if finished and is_correct(question, answer):
        return "correct"
    return "missed" if refused(answer) else "wrong"
