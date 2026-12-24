"""Score the 900 held-out QA answers and write benchmark/results.json."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from features import rows_for  # noqa: E402
from metrics import per_answer, summarize  # noqa: E402

from hallucination_detector.detector import WEIGHTS, combine  # noqa: E402

RESULTS = Path(__file__).with_name("results.json")

if __name__ == "__main__":
    rows, heads, results = rows_for("test"), json.loads(WEIGHTS.read_text()), {}
    labels, sources = [r["label"] for r in rows], [r["source"] for r in rows]
    for name, head in heads.items():
        scores = np.array([0.0 if r["meta"] else combine({n: r["features"][n] for n in head["weights"]}, head) for r in rows])
        top, answer_labels, answer_sources = per_answer(rows, scores)
        results[name] = {
            "sentence": summarize(labels, scores, head["threshold"], sources),
            "answer": summarize(answer_labels, top, head["threshold"], answer_sources),
        }
    results["flag_everything"] = {
        "sentence": summarize(labels, np.ones(len(labels)), 0.5, sources),
        "answer": summarize(answer_labels, np.ones(len(answer_labels)), 0.5, answer_sources),
    }
    results["counts"] = {"answers": len(answer_labels), "bad_answers": int(answer_labels.sum()),
                         "sentences": len(labels), "bad_sentences": int(sum(labels))}
    if RESULTS.exists():  # keep the reference numbers written by benchmark/lettucedetect_reference.py
        old = json.loads(RESULTS.read_text())
        results |= {k: old[k] for k in ("lettucedetect",) if k in old}
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    for level in ("sentence", "answer"):
        print(f"\n{level} level        precision recall   F1  (95% range)   AUROC")
        for name, r in results.items():
            if name != "counts":
                m = r[level]
                low, high = m["f1_range"]
                print(f"{name:20s} {m['precision']:8.1%} {m['recall']:7.1%} {m['f1']:6.1%} ({low:.1%}-{high:.1%}) {m['auroc']:.3f}")
