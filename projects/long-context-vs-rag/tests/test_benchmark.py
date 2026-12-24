import json

import numpy as np
import pytest

from benchmark.document import DATA, chunk_corpus, load_text
from benchmark.grading import body, cited_sections, is_correct, outcome
from benchmark.prompts import NOT_FOUND
from benchmark.retrieval import BM25, fuse

QUESTIONS = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
BY_ID = {q["id"]: q for q in QUESTIONS}


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_gold_evidence_is_quoted_from_the_named_sections(q):
    sections = {}
    for c in chunk_corpus("one_act"):
        sections[c.section] = sections.get(c.section, "") + c.text
    for s in q["sections"]:
        assert s in sections
    named = " ".join(sections[s] for s in q["sections"])
    for quote in q["evidence"]:
        assert quote in named


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_grader_accepts_gold_and_rejects_refusal(q):
    if q["kind"] == "unanswerable":
        assert is_correct(q, NOT_FOUND)
        assert outcome(q, "It is $20 an hour.") == "wrong"
    else:
        assert is_correct(q, q["answer"])
        assert outcome(q, NOT_FOUND) == "missed"


def test_citation_numbers_do_not_count_as_facts():
    assert not is_correct(BY_ID["q01"], "Employees get 5 days [s 10].")
    assert "10" not in body("Under section 10(2) you get 5 days [s 10].")
    assert cited_sections("Ten days [s 65, s 28A(1)].") == {"65", "28A"}


def test_wrong_weekday_is_rejected():
    assert not is_correct(BY_ID["q21"], "It moves to Monday.")
    assert is_correct(BY_ID["q21"], "It moves to the following Tuesday [s 45].")


def test_plausible_but_wrong_answers_are_rejected():
    everyone = ("An individual pays up to $10,000 and a company $20,000. An employee, a union "
                "representative, an employer or a Labour Inspector may recover them.")
    assert not is_correct(BY_ID["q18"], everyone)
    assert not is_correct(BY_ID["q23"], "Her employer may require proof after 3 days.")
    assert is_correct(BY_ID["q23"], "The employer must meet her reasonable expenses [s 68].")


def test_an_answer_that_was_cut_off_is_not_correct():
    assert outcome(BY_ID["q24"], "6 plus 10 equals 16 days, however", finished=False) == "wrong"


def test_no_text_is_lost_between_sections():
    chunks = chunk_corpus("two_acts")
    assert {c.act for c in chunks} == {"Holidays Act 2003",
                                       "Parental Leave and Employment Protection Act 1987"}
    assert max(len(c.text.split()) for c in chunks) < 700
    assert load_text("two_acts").startswith(load_text("one_act"))


def test_bm25_and_fusion_rank_the_obvious_match_first():
    bm = BM25(["sick leave days", "public holiday pay", "closedown period"])
    assert int(np.argmax(bm.scores("How many sick days?"))) == 0
    assert fuse([np.array([2, 0, 1]), np.array([2, 1, 0])])[0] == 2


def test_claude_request_caches_the_document_and_keeps_the_question_outside_it(monkeypatch):
    httpx2 = pytest.importorskip("httpx2")
    anthropic = pytest.importorskip("anthropic")
    from benchmark.models import ClaudeModel

    sent = {}

    def handle(request):
        sent.update(json.loads(request.content), beta=request.headers["anthropic-beta"])
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": "Ten days [s 65]."}], "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 8, "cache_read_input_tokens": 900,
                      "cache_creation_input_tokens": 0}})

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    model = ClaudeModel()
    model.client = anthropic.Anthropic(
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle)))
    reply = model.answer("THE ACT", "How many days?", cache=True)
    assert reply.text == "Ten days [s 65]."
    assert (reply.context_tokens, reply.question_tokens) == (900, 12)
    assert sent["system"][1] == {"type": "text", "text": "THE ACT",
                                 "cache_control": {"type": "ephemeral"}}
    assert sent["messages"][0]["content"] == "How many days?"
