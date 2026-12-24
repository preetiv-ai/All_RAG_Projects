"""Save the model's output for web/examples.json so the page can show results before the model has downloaded."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from hallucination_detector.detector import evidence_text  # noqa: E402
from hallucination_detector.nli import NLIModel  # noqa: E402
from hallucination_detector.text import clean_claim, split_sentences  # noqa: E402

model, saved = NLIModel(), []
for example in json.loads((ROOT / "web/examples.json").read_text()):
    claims = [clean_claim(s.text) for s in split_sentences(example["answer"])]
    pairs = [(evidence_text(c, example["passages"])[0], c) for c in claims]
    saved.append(np.exp(model.predict(pairs)).round(6).tolist())
(ROOT / "web/example_scores.json").write_text(json.dumps(saved) + "\n")
