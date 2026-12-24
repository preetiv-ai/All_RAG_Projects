"""Score every sentence once and keep the numbers, because the NLI model is the slow part (about 4 minutes on 4 cores)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from hallucination_detector.detector import evidence_text, feature_row  # noqa: E402
from hallucination_detector.nli import NLIModel  # noqa: E402
from hallucination_detector.text import clean_claim, is_meta, lexical_features  # noqa: E402
from ragtruth import CACHE, load_qa  # noqa: E402

TRAIN_SOURCES = 170  # about 1,000 answers; more changed little and takes longer


def examples_for(split: str):
    examples = load_qa(split)
    if split == "train":
        sources = sorted({e.source_id for e in examples})
        keep = set(np.random.default_rng(0).permutation(sources)[:TRAIN_SOURCES])
        examples = [e for e in examples if e.source_id in keep]
    return examples


def rows_for(split: str) -> list[dict]:
    path = CACHE / f"features_{split}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, pairs = [], []
    for example in examples_for(split):
        context = "\n".join(example.passages)
        for sentence, label in zip(example.sentences, example.labels):
            claim = clean_claim(sentence.text)
            pairs.append((evidence_text(claim, example.passages)[0], claim))
            rows.append(
                {"answer": example.id, "source": example.source_id, "model": example.model, "label": label,
                 "meta": is_meta(sentence.text), "features": lexical_features(sentence.text, context)}
            )
    print(f"{split}: scoring {len(pairs)} sentences")
    for row, probs in zip(rows, NLIModel().predict(pairs)):
        row["features"] = feature_row(row["features"], probs)
    path.write_text(json.dumps(rows))
    return rows


if __name__ == "__main__":
    for name in sys.argv[1:] or ("train", "test"):
        rows_for(name)
