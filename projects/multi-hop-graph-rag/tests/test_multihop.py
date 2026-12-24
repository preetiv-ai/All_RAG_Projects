import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from multihop.evaluate import f1, normalize  # noqa: E402
from multihop.pipeline import answer_multi_hop, answer_single_hop, clean_plan, resolve  # noqa: E402
from multihop.retriever import DATA, Passage, Retriever, load_corpus  # noqa: E402

CORPUS = [
    Passage(0, "Night Harbour", "Night Harbour is a 1961 film directed by Ana Brandt."),
    Passage(1, "Ana Brandt", "Ana Brandt was born in Lisbon in 1920."),
    Passage(2, "Lisbon", "Lisbon lies on the Tagus river."),
    Passage(3, "Oslo", "Oslo is the capital of Norway."),
]


class FakeLLM:
    """Plays back scripted outputs and remembers the prompts it was given."""

    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def ask(self, system, user, schema, turns=()):
        self.prompts.append(user)
        return self.outputs.pop(0)


@pytest.fixture
def retriever():
    return Retriever(CORPUS, "bm25")


def test_answers_carry_into_the_next_search(retriever):
    llm = FakeLLM(
        {"steps": ["Who directed Night Harbour?", "Where was #1 born?"]},
        {"answer": "Ana Brandt", "passage": 1},
        {"answer": "Lisbon", "passage": 1},
    )
    result = answer_multi_hop("Where was the director of Night Harbour born?", retriever, llm, k=1)
    assert result.answer == "Lisbon"
    assert [h.query for h in result.hops] == ["Who directed Night Harbour?", "Where was Ana Brandt born?"]
    assert [h.evidence for h in result.hops] == [0, 1]
    assert "Known facts:\nWho directed Night Harbour? Ana Brandt" in llm.prompts[2]


def test_missing_answer_searches_again_without_repeats(retriever):
    llm = FakeLLM(
        {"steps": ["Who directed Night Harbour?"]},
        {"answer": "", "passage": 0},
        {"answer": "Ana Brandt", "passage": 1},
    )
    hop = answer_multi_hop("Who directed Night Harbour? Ana Brandt?", retriever, llm, k=1).hops[0]
    assert hop.retried and hop.answer == "Ana Brandt"
    assert len(set(hop.retrieved)) == len(hop.retrieved) == 2


def test_plan_that_drops_an_answer_is_repaired(retriever):
    llm = FakeLLM(
        {"steps": ["Who directed Night Harbour?", "Where was that director born?"]},
        {"steps": ["Who directed Night Harbour?", "Where was #1 born?"]},
        {"answer": "Ana Brandt", "passage": 1},
        {"answer": "Lisbon", "passage": 1},
    )
    result = answer_multi_hop("Where was the director of Night Harbour born?", retriever, llm, k=1)
    assert result.answer == "Lisbon"
    assert "No later lookup uses #1." in llm.prompts[1]


def test_no_matching_passage_skips_the_model(retriever):
    llm = FakeLLM({"steps": ["zzz?"]})
    assert answer_multi_hop("zzz?", retriever, llm).answer == ""


def test_broken_chain_gives_no_answer(retriever):
    llm = FakeLLM(
        {"steps": ["Who directed Night Harbour?", "Where was #1 born?"]},
        {"answer": "", "passage": 0},
        {"answer": "", "passage": 0},
    )
    result = answer_multi_hop("q", retriever, llm)
    assert result.answer == "" and len(result.hops) == 1


@pytest.mark.parametrize("passage", [0, 9, -1])
def test_answer_without_a_real_passage_is_rejected(retriever, passage):
    result = answer_single_hop("Who directed Night Harbour?", retriever, FakeLLM({"answer": "X", "passage": passage}), k=1)
    assert result.answer == ""


@pytest.mark.parametrize("steps", [[], ["Where was #1 born?"], ["Who?", "Where is #2?"], ["Who?", "#0?"], ["a"] * 6])
def test_bad_plan_falls_back_to_the_question(steps):
    assert clean_plan(steps, "original") == ["original"]


def test_resolve_handles_two_references():
    assert resolve("When did #1 meet #2?", ["Ana", "Tom"]) == "When did Ana meet Tom?"


def test_corpus_and_labels_agree():
    import json

    corpus = load_corpus()
    assert [p.id for p in corpus] == list(range(len(corpus)))
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    assert all(0 <= s["passage"] < len(corpus) for q in questions for s in q["gold_steps"])
    test_ids = {q["id"] for q in questions if q["split"] == "test"}
    assert not test_ids & {q["id"] for q in questions if q["split"] == "dev"}


def test_answer_scoring():
    assert normalize("The U.S.") == ["us"]
    assert f1("Lisbon, Portugal", "Lisbon") == pytest.approx(2 / 3)
    assert f1("", "Lisbon") == 0
