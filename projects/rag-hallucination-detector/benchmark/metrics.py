import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score


def best_threshold(labels, scores) -> float:
    """The cut-off with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[np.argmax(f1[:-1])])


def per_answer(rows, scores):
    """An answer is as bad as its worst sentence."""
    top, labels, sources = {}, {}, {}
    for row, score in zip(rows, scores):
        key = row["answer"]
        top[key] = max(top.get(key, 0.0), score)
        labels[key] = max(labels.get(key, 0), row["label"])
        sources[key] = row["source"]
    return np.array(list(top.values())), np.array(list(labels.values())), list(sources.values())


def prf(labels, flags) -> dict:
    labels, flags = np.asarray(labels), np.asarray(flags)
    hit = int((labels * flags).sum())
    precision, recall = hit / max(flags.sum(), 1), hit / max(labels.sum(), 1)
    return {"precision": precision, "recall": recall, "f1": 2 * hit / max(labels.sum() + flags.sum(), 1)}


def summarize(labels, scores, threshold, sources, rounds=1000) -> dict:
    """Precision, recall, F1 and AUROC, with a 95% range for F1 from resampling whole questions."""
    labels, flags = np.asarray(labels), (np.asarray(scores) >= threshold).astype(int)
    out = prf(labels, flags) | {"auroc": float(roc_auc_score(labels, scores)), "flagged": float(flags.mean())}
    groups = {}
    for i, s in enumerate(sources):
        groups.setdefault(s, []).append(i)
    # Counts per question, so each resample is a sum rather than a re-score.
    counts = np.array([[(labels[g] * flags[g]).sum(), labels[g].sum() + flags[g].sum()] for g in groups.values()])
    picks = np.random.default_rng(0).integers(0, len(counts), (rounds, len(counts)))
    totals = counts[picks].sum(axis=1)
    out["f1_range"] = np.percentile(2 * totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist()
    return out
