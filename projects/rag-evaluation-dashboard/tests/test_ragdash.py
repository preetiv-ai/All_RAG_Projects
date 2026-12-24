import json

import pytest

from ragdash.judge_run import JUDGED
from ragdash.metrics import need_ranks, score
from ragdash.report import RESULTS, Report
from ragdash.strategies import NAMES, fuse


def test_a_need_is_met_by_any_of_its_passages():
    assert need_ranks([4, 9, 2], [[2, 9], [7]]) == [2, None]


def test_scores():
    assert score([2, None], "complete", 5) == 0
    assert score([2, 4], "complete", 5) == 1
    assert score([2, 4], "complete", 3) == 0
    assert score([2, 4], "recall", 3) == .5
    assert score([2, 4], "mrr", 5) == .5
    assert score([None], "mrr", 5) == 0


def test_fusion_prefers_passages_both_lists_like():
    assert fuse([1, 2, 3], [4, 2, 5])[0] == 2


@pytest.fixture
def report(tmp_path):
    def question(id, ranks):
        return {"id": id, "ranks": {n: ranks for n in NAMES}, "top": {}, "gold": [[1]]}
    sets = [{"id": "big", "questions": [question(f"b{i}", [1]) for i in range(9)]}, {"id": "small", "questions": [question("s", [None])]}]
    grades = {"b0": {n: {"verdict": "correct"} for n in NAMES}, "s": {n: {"verdict": "wrong"} for n in NAMES}}
    (tmp_path / "search.json").write_text(json.dumps({"sets": sets}))
    (tmp_path / "answers.json").write_text(json.dumps({"model": "m", "judge": "j", "answers": grades}))
    return Report(tmp_path)


def test_each_set_counts_equally(report):
    assert report.average("hybrid", "complete", 5) == .5
    assert report.average("hybrid", "complete", 5, ["big"]) == 1


def test_the_same_scores_give_no_lead(report):
    assert report.lead("hybrid", "keyword", "complete", 5) == (0, 0, 0)


def test_grades_split_by_evidence(report):
    n = len(NAMES)
    assert report.correct_by_evidence() == ((n, n), (0, n))
    assert report.verdicts("hybrid", ["small"]) == {"correct": 0, "partly": 0, "wrong": 1, "no answer": 0}


def test_saved_results_are_complete():
    r = Report(RESULTS)
    assert len(r.questions) == 380 and len(r.answers) == 72
    for q in r.questions.values():
        passages = r.sets[q["set"]]["passages"]
        assert all(str(i) in passages for ids in q["top"].values() for i in ids)
    assert all(set(a) == set(JUDGED) for a in r.answers.values())


@pytest.mark.parametrize("sets,metric", [([], "complete"), (["code"], "mrr"), (["notes", "wikipedia"], "recall")])
def test_the_page_runs(sets, metric):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    page = AppTest.from_file(str(RESULTS.parent / "app.py"), default_timeout=60).run()
    page.multiselect[0].set_value(sets)
    page.selectbox[0].set_value(metric)
    page.run()
    assert not page.exception
