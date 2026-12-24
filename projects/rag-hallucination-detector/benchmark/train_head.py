"""Fit the small logistic-regression head and choose its cut-off, on the training split only."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1]))
from features import rows_for  # noqa: E402
from metrics import best_threshold  # noqa: E402

from hallucination_detector.detector import WEIGHTS, with_number_rule  # noqa: E402

LEXICAL = ["missing_words", "missing_pairs", "missing_numbers", "missing_names", "log_length"]
NLI = ["log_entailment", "log_contradiction"]


def fit(rows: list[dict], names: list[str]) -> dict:
    rows = [r for r in rows if not r["meta"]]
    x = np.array([[r["features"][n] for n in names] for r in rows])
    y = np.array([r["label"] for r in rows])
    groups = [r["source"] for r in rows]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    # The cut-off comes from held-out folds, and no question appears in two folds.
    held_out = cross_val_predict(model, x, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
    if "missing_numbers" in names:
        shown = [{n: r["features"][n] for n in names} for r in rows]
        held_out = np.array([with_number_rule(s, row) for s, row in zip(held_out, shown)])
    model.fit(x, y)
    scaler, head = model[0], model[1]
    weights = head.coef_[0] / scaler.scale_
    return {
        "bias": float(head.intercept_[0] - (weights * scaler.mean_).sum()),
        "weights": {n: float(w) for n, w in zip(names, weights)},
        "threshold": best_threshold(y, held_out),
    }


if __name__ == "__main__":
    train = rows_for("train")
    heads = {"full": fit(train, LEXICAL + NLI), "lexical": fit(train, LEXICAL), "nli": fit(train, NLI)}
    WEIGHTS.write_text(json.dumps(heads, indent=2) + "\n")
    print(json.dumps(heads, indent=2))
