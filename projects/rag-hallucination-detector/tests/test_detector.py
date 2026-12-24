import json
from pathlib import Path

import numpy as np
import pytest

from hallucination_detector import HallucinationDetector
from hallucination_detector.pipeline import BM25Retriever, CheckedRAG

EXAMPLES = json.loads((Path(__file__).parents[1] / "web/examples.json").read_text())


@pytest.fixture(scope="module")
def detector():
    return HallucinationDetector()  # downloads the 87 MB model on first use


def flagged(report):
    return [s.text for s in report.flagged]


def test_added_detail_is_flagged(detector):
    report = detector.check(EXAMPLES[0]["answer"], EXAMPLES[0]["passages"])
    assert flagged(report) == ["Free parking for 60 cars is available behind the building."]
    assert report.has_hallucination
    assert "parking" not in report.supported_answer()


def test_reversed_fact_is_contradicted(detector):
    report = detector.check(EXAMPLES[1]["answer"], EXAMPLES[1]["passages"])
    verdicts = {s.text: s.verdict for s in report.sentences}
    assert verdicts["Later cancellations keep the bond."] == "contradicted"


def test_wrong_number_is_flagged(detector):
    report = detector.check(EXAMPLES[3]["answer"], EXAMPLES[3]["passages"])
    assert flagged(report) == ["The weekly compost collection costs $95 a year for a 25 litre bin."]


def test_supported_answer_passes(detector):
    report = detector.check(EXAMPLES[2]["answer"], EXAMPLES[2]["passages"])
    assert flagged(report) == [] and not report.has_hallucination
    assert report.supported_answer() == EXAMPLES[2]["answer"]


def test_saying_it_does_not_know_is_not_flagged(detector):
    report = detector.check("Unable to answer based on given passages.", EXAMPLES[0]["passages"])
    assert report.sentences[0].verdict == "no_claim" and not report.has_hallucination


def test_empty_inputs(detector):
    assert detector.check("", ["Something."]).sentences == []
    assert detector.check("The hall seats 120 people.", []).has_hallucination


def test_threshold_controls_strictness():
    text, passages = EXAMPLES[0]["answer"], EXAMPLES[0]["passages"]
    strict = HallucinationDetector("lexical", threshold=0.0).check(text, passages)
    lenient = HallucinationDetector("lexical", threshold=1.0).check(text, passages)
    assert len(strict.flagged) == len(strict.sentences) and lenient.flagged == []


def test_model_reads_contradiction_and_entailment(detector):
    evidence = "The wettest month is August, and the driest is April."
    probs = np.exp(detector.nli.predict([(evidence, "April is the driest month."), (evidence, "April is the wettest month.")]))
    assert probs[0].argmax() == 1 and probs[1].argmax() == 0


def test_pipeline_retrieves_then_checks():
    corpus = [p for e in EXAMPLES for p in e["passages"]]
    rag = CheckedRAG(corpus, lambda question, passages: "It costs $85 a year.", HallucinationDetector("lexical"))
    result = rag.ask("How much is the compost collection?")
    assert "compost" in result.passages[0].lower()
    assert result.report.sentences[0].text == "It costs $85 a year."


def test_retriever_returns_nothing_for_unrelated_questions():
    assert BM25Retriever(["The hall seats 120 people."])("zebra") == []
