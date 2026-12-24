"""Load the Acts and split them into section-level chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
HOLIDAYS = ("Holidays Act 2003", "holidays_act_2003.md")
PARENTAL = ("Parental Leave and Employment Protection Act 1987", "parental_leave_act_1987.md")

# The questions are always about the Holidays Act. "two_acts" adds a longer, similar-sounding
# Act after it, so both pipelines have to cope with more text and more near-misses.
CORPORA = {"one_act": [HOLIDAYS], "two_acts": [HOLIDAYS, PARENTAL]}

HEADING = re.compile(r"^(#{1,6}) (.+)$", re.M)
SECTION = re.compile(r"^(\d+[A-Z]*) \S")


@dataclass(frozen=True)
class Chunk:
    act: str
    section: str  # "" for text that is not in a numbered section
    text: str


def load_text(corpus: str) -> str:
    """The whole corpus as one string, exactly what the full-context pipeline sees."""
    parts = []
    for title, name in CORPORA[corpus]:
        body = (DATA / name).read_text(encoding="utf-8").strip()
        parts.append(f"===== {title} =====\n{body}")
    return "\n\n".join(parts)


def _split_long(text: str, max_words: int) -> list[str]:
    """Split on paragraph breaks so that no piece is much longer than max_words."""
    pieces, current, count = [], [], 0
    for para in text.split("\n\n"):
        words = len(para.split())
        if current and count + words > max_words:
            pieces.append("\n\n".join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_corpus(corpus: str, max_words: int = 300) -> list[Chunk]:
    """One chunk per section; long sections become several chunks that repeat the heading."""
    chunks = []
    for title, name in CORPORA[corpus]:
        text = (DATA / name).read_text(encoding="utf-8")
        marks = list(HEADING.finditer(text))
        in_schedule = False
        for mark, following in zip(marks, marks[1:] + [None]):
            heading = mark.group(2).strip()
            body = text[mark.end():following.start() if following else len(text)].strip()
            if heading.startswith("Schedule") or re.match(r".* Amendment Act \d{4}$", heading):
                in_schedule = True  # clause numbers restart here, so they are not sections
            number = SECTION.match(heading)
            section = number.group(1) if number and not in_schedule else ""
            if len(body.split()) < 5:
                continue
            for piece in _split_long(body, max_words):
                label = f"section {heading}" if section else heading
                chunks.append(Chunk(title, section, f"[{title}, {label}]\n{piece}"))
    return chunks
