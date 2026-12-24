"""Shared text helpers. engine.js mirrors `tokenize`; change both together."""
import re

STOP = set(
    "a an and are as at be been but by can could do does for from had has have how i if in into is it its "
    "me my no not of on or our should so such than that the their them then there these they this those to "
    "up us was we were what when where which while who whose why will with would you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?:])\s+(?=[A-Z`\"(])|\n+")


def stem(word: str) -> str:
    """Light plural and suffix folding: enough to match pods/pod and scheduling/schedule."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        parts = [tok] + (re.split(r"[.-]", tok) if re.search(r"[.-]", tok) else [])
        out.extend(stem(p) for p in parts if p and p not in STOP)
    return out


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if len(s.strip()) > 15]
