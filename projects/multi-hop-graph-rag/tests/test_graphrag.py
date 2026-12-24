import json
from types import SimpleNamespace

import pytest

from graphrag import claude, llm_extract
from graphrag.entities import Linker, key
from graphrag.evaluate import load_questions
from graphrag.extract import extract_chunk
from graphrag.ingest import clean, front_matter, split_sections
from graphrag.retrieve import top
from graphrag.text import tokenize

ENTITIES = {
    "cronjob": {"name": "CronJob", "aliases": ["CronJob"]},
    "job": {"name": "Job", "aliases": ["Job"]},
    "service": {"name": "Service", "aliases": ["Service"]},
    "network-policy": {"name": "Network Policy", "aliases": ["Network Policy"]},
    "cni": {"name": "CNI", "aliases": ["network plugin"]},
}
LINKER = Linker(ENTITIES)


def triples(text):
    return [(t["source"], t["relation"], t["target"]) for t in extract_chunk({"id": 0, "text": text}, LINKER)]


def test_tokens_match_across_word_forms():
    assert tokenize("Scheduling Pods") == tokenize("schedule pod")
    assert "backofflimit" in tokenize("`.spec.backoffLimit`")


def test_key_ignores_case_spacing_and_plurals():
    assert key("Network Policies") == key("NetworkPolicy")
    assert key("StorageClasses") == key("storage class")


def test_common_words_are_linked_only_when_capitalised():
    assert LINKER.find("a cloud service") == []
    assert [e for *_, e in LINKER.find("a Service")] == ["service"]
    assert [e for *_, e in LINKER.find("a cloud service", query=True)] == ["service"]


def test_active_and_passive_give_the_same_direction():
    assert triples("A CronJob creates Jobs on a schedule.") == [("cronjob", "creates", "job")]
    assert triples("Every Job created by a CronJob is counted.") == [("cronjob", "creates", "job")]
    assert triples("Network policies are implemented by the network plugin.") == [("cni", "implements", "network-policy")]


def test_negated_sentences_give_no_relation():
    assert triples("A CronJob does not create a Job in this case.") == []


def test_markdown_is_cleaned():
    meta, body = front_matter('---\ntitle: "Jobs"\naka:\n- Batch\n---\nA {{< glossary_tooltip term_id="job" >}} [runs](/x/).\n```\ncode\n```\n')
    assert meta["title"] == "Jobs" and meta["aka"] == ["Batch"]
    assert clean(body, {"job": "Job"}).strip() == "A Job runs."


def test_sections_keep_their_heading_path():
    parts = [(p, a) for p, a, _ in split_sections("intro\n## One\nx\n### Two {#two-id}\ny")]
    assert parts == [([], ""), (["One"], "one"), (["One", "Two"], "two-id")]


def test_every_question_has_evidence_in_the_corpus(loaded):
    questions = load_questions(loaded[0])
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(len(q["hops"]) == (2 if q["type"] == "multi" else 1) for q in questions)


def test_graph_edges_point_at_real_evidence(loaded):
    chunks, graph, *_ = loaded
    for edge in graph["edges"]:
        assert edge["source"] in graph["entities"] and edge["target"] in graph["entities"]
        for chunk, sentence in edge["evidence"]:
            assert sentence in chunks[chunk]["text"]


def test_bridge_finds_the_fact_plain_search_misses(loaded, retriever):
    """The question names CronJob. The answer is on the Jobs page, which only the graph connects to it."""
    chunks, _, _, bm25, _ = loaded
    question = "How many times are the objects that a CronJob creates retried before they are considered failed?"
    has_answer = lambda ids: any("backoffLimit` is set by default to 6" in chunks[c]["text"] for c in ids)
    result = retriever.rank(question)
    assert "job" in result["bridges"]
    assert has_answer(top(result["scores"], 5))
    assert not has_answer(top(bm25.scores(question), 5))


def test_unknown_words_do_not_crash(retriever):
    assert isinstance(retriever.rank("zzqx flurble")["scores"], dict)
    assert isinstance(retriever.rank("")["scores"], dict)


class FakeClaude:
    """Stands in for the API and records the request."""

    def __init__(self, text, stop_reason="end_turn"):
        self.calls, reply = [], SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: self.calls.append(kw) or reply))


def test_claude_relations_need_known_entities_and_real_evidence():
    text = "A CronJob creates Jobs on a repeating schedule."
    good = {"source": "cronjob", "relation": "creates", "target": "job", "evidence": text}
    reply = json.dumps({"relations": [good, {**good, "evidence": "Made up."}, {**good, "target": "pod"}]})
    assert llm_extract.extract_chunk({"id": 3, "text": text}, LINKER, FakeClaude(reply)) == [{**good, "chunk": 3}]


def test_claude_answer_sends_numbered_passages_and_reports_refusals():
    api = FakeClaude("Six times [1].")
    passages = [{"title": "Jobs", "heading": "Backoff", "text": "Default is 6."}]
    assert claude.answer("How many?", passages, api) == "Six times [1]."
    assert '<passage number="1"' in api.calls[0]["messages"][0]["content"]
    with pytest.raises(RuntimeError, match="refusal"):
        claude.answer("How many?", passages, FakeClaude("", "refusal"))
