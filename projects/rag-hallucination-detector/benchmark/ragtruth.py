"""Download RAGTruth (MIT, https://github.com/ParticleMedia/RAGTruth) and turn its QA part into labelled sentences."""

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from hallucination_detector.text import Span, split_sentences

URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/{}.jsonl"
CACHE = Path(__file__).parent / "data"


@dataclass
class Example:
    id: str
    source_id: str
    model: str
    split: str
    question: str
    passages: list[str]
    answer: str
    sentences: list[Span]
    labels: list[int]  # 1 where a human marked part of the sentence as hallucinated


def _rows(name: str) -> list[dict]:
    path = CACHE / f"{name}.jsonl"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL.format(name), path)
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def split_passages(text: str) -> list[str]:
    parts = re.split(r"(?:^|\n+)passage \d+:", text)
    return [p.strip() for p in parts if p.strip()]


def load_qa(split: str) -> list[Example]:
    sources = {r["source_id"]: r for r in _rows("source_info") if r["task_type"] == "QA"}
    examples = []
    for row in _rows("response"):
        source = sources.get(row["source_id"])
        if source is None or row["split"] != split:
            continue
        sentences = split_sentences(row["response"])
        labels = [int(any(_overlaps(row["response"], s, l) for l in row["labels"])) for s in sentences]
        examples.append(
            Example(
                row["id"], row["source_id"], row["model"], split, source["source_info"]["question"],
                split_passages(source["source_info"]["passages"]), row["response"], sentences, labels,
            )
        )
    return examples


def _overlaps(answer: str, sentence: Span, label: dict) -> bool:
    shared = answer[max(sentence.start, label["start"]) : min(sentence.end, label["end"])]
    return len(re.findall(r"[A-Za-z0-9]", shared)) >= 2
