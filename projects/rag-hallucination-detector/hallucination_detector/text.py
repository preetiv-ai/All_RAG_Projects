"""Sentence splitting and word-level evidence. No model needed.

web/detector.js is a line-for-line port of this file; tests/test_js_parity.py
checks that both give the same numbers. Change them together.
"""

import math
import re
from dataclasses import dataclass

STOPWORDS = frozenset(
    """a an the and or but if then so of in on at to for from by with as is are was were be been being
    it its this that these those there here which who whom whose what when where why how not no nor do does
    did done has have had having can could may might must shall should will would you your yours we our us
    they their them he she his her i me my also such than too very just more most some any each other into
    over under about between through during both either only own same while because however therefore
    based given provided passage passages context according mention mentions mentioned state states stated""".split()
)

ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof st vs etc e.g i.e inc ltd co corp no fig approx dept est jr sr u.s u.k a.m p.m".split()
)

# Sentences about the answer itself ("I can't tell from the passages") make no factual claim to check.
META = re.compile(
    r"unable to (?:answer|determine|provide)|(?:cannot|can't|can not|could not|impossible to|difficult to|not possible to)"
    r" (?:answer|determine|be determined|give a definitive|provide a)"
    r"|(?:passages?|context|text|documents?)(?: provided| given)? (?:do|does|did)(?: not|n't)"
    r"|(?:is|are) (?:no|not enough|insufficient) (?:information|mention)",
    re.IGNORECASE,
)

_BOUNDARY = re.compile(r"[.!?]+[\"')\]\u201d\u2019]*(?=\s+[\"'(\[\u201c\u2018]*[A-Z0-9])|\n+")
_LIST_MARKER = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*\u2022])\s*$")
_WORD = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?|\d+(?:[.,]\d+)*")
_NAME = re.compile(r"[A-Z][A-Za-z]+")


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int


def split_sentences(text: str) -> list[Span]:
    """Split text into sentences, keeping character offsets into the original."""
    pieces: list[Span] = []
    start = 0

    def push(end: int) -> None:
        raw = text[start:end]
        body = raw.strip()
        if re.search(r"[A-Za-z0-9]", body):
            offset = start + len(raw) - len(raw.lstrip())
            pieces.append(Span(body, offset, offset + len(body)))

    for match in _BOUNDARY.finditer(text):
        before = text[start : match.start()]
        if not match.group().startswith("\n"):
            last = before.split()[-1].lower().lstrip("(\"'") if before.split() else ""
            if match.group().startswith(".") and (last in ABBREVIATIONS or re.fullmatch(r"[a-z]", last)):
                continue
            if _LIST_MARKER.match(before + "."):  # "1." belongs to the item that follows it
                continue
        push(match.end())
        start = match.end()
    push(len(text))
    return pieces


def stem(word: str) -> str:
    word = re.sub(r"['\u2019]s$", "", word.lower())
    for suffix in ("ing", "edly", "ed", "ies", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(word) > 3 and word.endswith("e"):  # price, prices and priced all become "pric"
        word = word[:-1]
    return re.sub(r"([a-z])\1$", r"\1", word)  # stopped -> stop


def _is_number(token: str) -> bool:
    return token[0].isdigit()


def content_words(text: str) -> list[str]:
    """Stemmed words that carry meaning, plus numbers with thousands separators removed."""
    words = []
    for token in _WORD.findall(text):
        if _is_number(token):
            words.append(token.replace(",", ""))
        elif token.lower() not in STOPWORDS and len(token) > 1:
            words.append(stem(token))
    return words


def lexical_features(sentence: str, context: str) -> dict[str, float]:
    """How much of the sentence's wording is missing from the context."""
    body = re.sub(r"^\s*(?:\d{1,2}[.)]|[-*\u2022])\s+", "", sentence)
    body = re.sub(r"\bpassages? \d(?:(?:,| and|, and) \d)*", "", body, flags=re.IGNORECASE)
    words = content_words(body)
    source = content_words(context)
    known = set(source)
    pairs = list(zip(words, words[1:]))
    known_pairs = set(zip(source, source[1:]))
    numbers = [w for w in words if _is_number(w)]
    names = [stem(m.group()) for m in _NAME.finditer(body) if m.start() > 0 and m.group().lower() not in STOPWORDS]

    def missing(items, pool) -> float:
        return sum(i not in pool for i in items) / len(items) if items else 0.0

    return {
        "missing_words": missing(words, known),
        "missing_pairs": missing(pairs, known_pairs),
        "missing_numbers": missing(numbers, known),
        "missing_names": missing(names, known),
        "log_length": math.log1p(len(words)),
    }


def is_meta(sentence: str) -> bool:
    return bool(META.search(sentence))


def rank_evidence(sentence: str, passages: list[str], limit: int) -> list[tuple[int, str]]:
    """The passage sentences that share most wording with the claim, as (passage index, text)."""
    wanted = set(content_words(sentence))
    scored = []
    for index, passage in enumerate(passages):
        for span in split_sentences(passage):
            words = set(content_words(span.text))
            overlap = len(wanted & words)
            scored.append((-(overlap / math.sqrt(len(words) + 1)), len(scored), index, span.text))
    scored.sort(key=lambda row: row[:2])
    return [(index, text) for _, _, index, text in scored[:limit]]


_LEAD_IN = re.compile(
    r"^(?:(?:based on|according to|as (?:stated|mentioned|per)(?: in)?)[^,.]{0,60}(?:passages?|context|text|information|sources?|documents?)"
    r"[^,.]{0,30},\s*|passages? \d (?:also )?(?:states?|mentions?|says?|notes?|explains?|suggests?) (?:that )?)",
    re.IGNORECASE,
)


def clean_claim(sentence: str) -> str:
    """Drop list markers and "Based on the passages," so the model sees only the claim."""
    claim = re.sub(r"^\s*(?:\d{1,2}[.)]|[-*\u2022])\s+", "", sentence)
    claim = _LEAD_IN.sub("", claim)
    return claim[:1].upper() + claim[1:]
