import math
import random

import numpy as np
import pytest

from reranker.data import bm25_search
from reranker.metrics import hit, mrr, ndcg, paired_bootstrap
from reranker.report import rank
from reranker.train import build_groups


def test_ndcg_perfect_and_empty():
    assert ndcg(["a", "b", "c"], {"a", "b"}) == pytest.approx(1.0)
    assert ndcg(["x", "y"], {"a"}) == 0.0


def test_ndcg_hand_computed():
    # one of two relevant answers, at rank 2
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg(["x", "a"], {"a", "b"}) == pytest.approx(expected)


def test_ndcg_ignores_results_past_k():
    assert ndcg(["x"] * 10 + ["a"], {"a"}) == 0.0


def test_mrr_and_hit():
    assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert hit(["x", "a"], {"a"}, 1) == 0.0
    assert hit(["x", "a"], {"a"}, 5) == 1.0


def test_bootstrap_sign_and_interval():
    a = np.zeros(200)
    r = paired_bootstrap(a, a + 0.1)
    assert r["low"] == pytest.approx(0.1) and r["high"] == pytest.approx(0.1)
    noise = np.random.default_rng(1).normal(0, 1, 200)
    r = paired_bootstrap(a, noise - noise.mean())
    assert r["low"] < 0 < r["high"]


def test_groups_put_the_positive_first_and_never_use_a_relevant_negative():
    split = {"q": {"query": "?", "relevant": ["p1", "p2"], "candidates": ["p2", "n1", "n2", "n3", "p1", "n4"]}}
    groups = build_groups(split, 3, random.Random(0))
    assert sorted(g[1][0] for g in groups) == ["p1", "p2"]
    for _, docs in groups:
        assert len(set(docs)) == 4
        assert not {"p1", "p2"} & set(docs[1:])


def test_groups_skip_questions_without_enough_negatives():
    split = {"q": {"query": "?", "relevant": ["p"], "candidates": ["p", "n1"]}}
    assert build_groups(split, 3, random.Random(0)) == []


def test_retrieved_positives_drop_answers_bm25_missed():
    split = {"q": {"query": "?", "relevant": ["found", "missed"], "candidates": ["n1", "found", "n2", "n3"]}}
    assert len(build_groups(split, 3, random.Random(0))) == 2
    kept = build_groups(split, 3, random.Random(0), "retrieved")
    assert [g[1][0] for g in kept] == ["found"]


def test_bm25_finds_the_matching_document():
    corpus = {"1": "mortgage rates and home loans", "2": "bonds pay a coupon", "3": "stock options expire"}
    assert bm25_search(corpus, {"q": "home loan"}, k=2)["q"][0] == "1"


def test_rank_depth_limits_the_candidates():
    scores = {"a": 1.0, "b": 2.0, "c": 3.0}
    assert rank(scores) == ["c", "b", "a"]
    assert rank(scores, 2, ["a", "b", "c"]) == ["b", "a"]
