"""Ranking metrics with binary relevance, plus a paired bootstrap."""
import math

import numpy as np


def ndcg(ranking, relevant, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranking[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def mrr(ranking, relevant, k=10):
    return next((1 / (i + 1) for i, d in enumerate(ranking[:k]) if d in relevant), 0.0)


def hit(ranking, relevant, k=1):
    return float(any(d in relevant for d in ranking[:k]))


def score_all(rankings, relevant):
    """Per-question metric arrays, in the order of `rankings`."""
    return {
        "ndcg@10": np.array([ndcg(r, relevant[q]) for q, r in rankings.items()]),
        "mrr@10": np.array([mrr(r, relevant[q]) for q, r in rankings.items()]),
        "hit@1": np.array([hit(r, relevant[q], 1) for q, r in rankings.items()]),
        "hit@5": np.array([hit(r, relevant[q], 5) for q, r in rankings.items()]),
    }


def paired_bootstrap(a, b, n=10_000, seed=0):
    """Mean of b - a with a 95% confidence interval, resampling questions."""
    diff = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(diff.mean()), "low": float(lo), "high": float(hi)}
