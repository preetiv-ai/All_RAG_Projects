"""Reference point: LettuceDetect base (150M parameters, MIT), which was trained on RAGTruth's own training split.

Needs `pip install lettucedetect` (this pulls in PyTorch). Takes about 12 minutes on 4 cores.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from evaluate import RESULTS  # noqa: E402
from metrics import summarize  # noqa: E402
from ragtruth import load_qa  # noqa: E402

from lettucedetect.models.inference import HallucinationDetector  # noqa: E402

MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"

if __name__ == "__main__":
    detector = HallucinationDetector(method="transformer", model_path=MODEL)
    scores, labels, sources, answer_scores, answer_labels, answer_sources = [], [], [], [], [], []
    for example in load_qa("test"):
        spans = detector.predict(
            context=example.passages, question=example.question, answer=example.answer, output_format="spans"
        )
        sentence_scores = [
            max((p["confidence"] for p in spans if p["start"] < s.end and p["end"] > s.start), default=0.0)
            for s in example.sentences
        ]
        scores += sentence_scores
        labels += example.labels
        sources += [example.source_id] * len(example.labels)
        answer_scores.append(max(sentence_scores, default=0.0))
        answer_labels.append(max(example.labels, default=0))
        answer_sources.append(example.source_id)
    results = json.loads(RESULTS.read_text())
    # Its spans are already its decisions, so any span counts as a flag.
    results["lettucedetect"] = {
        "sentence": summarize(labels, np.array(scores), 1e-6, sources),
        "answer": summarize(answer_labels, np.array(answer_scores), 1e-6, answer_sources),
    }
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["lettucedetect"], indent=2))
