"""Scores for one question."""
CUTOFFS = (1, 3, 5, 10)
METRICS = {
    "complete": "All evidence found",
    "recall": "Share of evidence found",
    "mrr": "How high the first right passage is (MRR)",
}


def need_ranks(ranking, gold):
    """For each need, the place of the first passage that satisfies it, or None."""
    return [next((n for n, i in enumerate(ranking, 1) if i in need), None) for need in gold]


def score(ranks, metric, k):
    """`ranks` is what need_ranks returned."""
    found = [r for r in ranks if r and r <= k]
    if metric == "complete":
        return float(len(found) == len(ranks))
    if metric == "recall":
        return len(found) / len(ranks)
    if metric == "mrr":
        return 1 / min(found) if found else 0.0
    raise ValueError(metric)

