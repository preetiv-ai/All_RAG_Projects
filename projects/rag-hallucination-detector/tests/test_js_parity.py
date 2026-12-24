"""The browser demo must compute the same evidence and features as the Python package."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hallucination_detector.text import clean_claim, lexical_features, rank_evidence, split_sentences

ROOT = Path(__file__).parents[1]
EXTRA = {
    "passages": ["Mr. Lee\u2019s caf\u00e9 (est. 1998) sells 1,200 pies a day. It opens at 6 a.m. daily!\nIt\u2019s cash only."],
    "answer": "Based on the passages, the caf\u00e9 sells 1200 pies.\n\n1. It\u2019s cash-only.\n* \u201cPassage 1\u201d says it opened in 1998. "
    "Unable to determine the owner. Nice Auckland caf\u00e9s cost $3.50, e.g. Lee's.",
}


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_javascript_matches_python():
    cases = json.loads((ROOT / "web/examples.json").read_text()) + [EXTRA]
    run = subprocess.run(
        ["node", str(ROOT / "tests/parity.mjs")], input=json.dumps(cases), capture_output=True, text=True, check=True
    )
    for case, found in zip(cases, json.loads(run.stdout), strict=True):
        spans = split_sentences(case["answer"])
        assert [(s.text, s.start, s.end) for s in spans] == [(f["text"], f["start"], f["end"]) for f in found]
        for span, js in zip(spans, found):
            claim = clean_claim(span.text)
            assert js["claim"] == claim
            assert js["features"] == pytest.approx(lexical_features(span.text, "\n".join(case["passages"])))
            assert js["evidence"] == [list(e) for e in rank_evidence(claim, case["passages"], 3)]
