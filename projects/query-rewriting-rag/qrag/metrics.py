"""Hit@k, Recall@k and MRR, plus a confidence interval for the difference between two methods."""
import numpy as np


def hit(ranked: list[str], relevant: set, k: int = 5) -> int:
    """1 if any relevant passage is in the top k."""
    return int(any(p in relevant for p in ranked[:k]))


def recall(ranked: list[str], relevant: set, k: int = 5) -> float:
    """Share of the relevant passages that are in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant)


def rr(ranked: list[str], relevant: set, k: int = 10) -> float:
    return next((1 / i for i, p in enumerate(ranked[:k], 1) if p in relevant), 0.0)


def paired_gain(before, after, groups, n: int = 5000, seed: int = 0) -> dict:
    """Mean gain with a 95% bootstrap interval.

    Questions from one conversation are not independent, so whole conversations are resampled.
    """
    diff = np.asarray(after, float) - np.asarray(before, float)
    _, idx = np.unique(groups, return_inverse=True)
    totals, sizes = np.bincount(idx, diff), np.bincount(idx)
    pick = np.random.default_rng(seed).integers(0, len(sizes), (n, len(sizes)))
    means = totals[pick].sum(1) / sizes[pick].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"gain": float(diff.mean()), "low": float(low), "high": float(high),
            "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum())}
