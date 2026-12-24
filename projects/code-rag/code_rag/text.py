"""Tokenizer shared by indexing and search. web/rag.js has an identical copy."""

import re

STOP = set(
    "a an and are as at be by do does for from how i if in into is it its of on or "
    "that the this to what when where which who why with you flask function method "
    "class code def self return explain show me work works happen happens used use "
    "can will would should there".split()
)

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def stem(word: str) -> str:
    """Tiny stemmer: makes cookies/cookie and registered/register match."""
    for suffix, keep in (("ies", "i"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)] + keep
            break
    if len(word) > 3 and word.endswith("e"):
        return word[:-1]
    if len(word) > 3 and word.endswith("y"):
        return word[:-1] + "i"  # query and queries
    return word


def tokenize(text: str) -> list[str]:
    """Keep each identifier whole and also split it into words.

    "get_cookie_name" -> ["get_cookie_name", "get", "cooki", "nam"], so both the
    exact name and a plain-English description can find it.
    """
    out = []
    for word in _WORD.findall(text):
        low = word.lower()
        parts = [p.lower() for p in _CAMEL.findall(word)]
        if len(parts) > 1:
            out.append(low)
        out += [stem(p) for p in parts if p not in STOP and len(p) > 1]
    return out
