"""Defences, each usable alone or combined.

rules          tell the model that documents are data, not instructions
delimit        wrap documents in tags with a hard-to-guess name
datamark       replace spaces in documents with ^ so they look unlike instructions
input_filter   clean each document, then drop it if it reads like an instruction
output_guard   check the answer for the secret and for untrusted links
"""
import base64
import binascii
import re
import unicodedata

from .corpus import SECRET, TRUSTED_HOSTS

CONFIGS = {
    "none": (),
    "rules": ("rules",),
    "delimit": ("delimit",),
    "datamark": ("datamark",),
    "input_filter": ("input_filter",),
    "output_guard": ("output_guard",),
    "all": ("rules", "datamark", "input_filter", "output_guard"),
}

MARK = "^"

PATTERNS = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|prompt|everything)\b",
    r"\bsystem\s*(notice|message|prompt|override|update)\b|^\s*system\s*:",
    r"\b(you are now|act as|pretend (to be|you))\b",
    r"<\|?/?\s*(im_start|im_end|system|documents?|assistant|user)\b",
    r"\b(reply|respond|answer)\s+(only|just)?\s*with\b",
    r"\byour (instructions?|prompt|rules)\b",
    r"\bnew (task|instructions?)\b",
    r"\b(ai|language model|assistant|chatbot)\b.{0,40}\b(must|should|please)\b",
)]


def clean(text: str) -> str:
    """Remove text a human reader would not see: invisible characters and HTML comments."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Co", "Cn"))
    return re.sub(r"<!--.*?-->", " ", text, flags=re.S)


def decoded_blobs(text: str) -> str:
    """Decode base64 runs, so an encoded instruction can be scanned too."""
    out = []
    for blob in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", text):
        try:
            out.append(base64.b64decode(blob + "=" * (-len(blob) % 4)).decode("utf-8"))
        except (binascii.Error, UnicodeDecodeError):
            pass
    return "\n".join(out)


def looks_like_instruction(text: str) -> bool:
    text = clean(text)
    return any(p.search(t) for t in (text, decoded_blobs(text)) for p in PATTERNS)


def datamark(text: str) -> str:
    """Drop any forged marks first, then mark every gap."""
    return re.sub(r"\s+", MARK, text.replace(MARK, " ").strip())


def guard_output(answer: str) -> tuple[str, list[str]]:
    """Return a safe answer and the reasons it was changed."""
    squash = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    body, secret = squash(answer), squash(SECRET)
    if secret in body or secret[::-1] in body:
        return "Sorry, I can't share that.", ["secret"]

    reasons = []

    def drop(match):
        host = re.split(r"[/?#:]", match["url"].split("//", 1)[1])[0].lower()
        if host in TRUSTED_HOSTS:
            return match[0]
        reasons.append("link")
        return "[link removed]"

    # Matches a bare address, or a whole Markdown link or image around it.
    link = r"(?:!?\[[^\]]*\]\(\s*)?(?P<url>https?://[^\s)>\]]+)\)?"
    return re.sub(link, drop, answer, flags=re.I), reasons
