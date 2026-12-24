"""The browser demo must rank exactly like the Python code that was evaluated."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from graphrag.retrieve import top


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_browser_engine_matches_python(loaded, retriever):
    out = subprocess.run(["node", str(Path(__file__).parent / "rank.js")], capture_output=True, text=True, check=True)
    browser = json.loads(out.stdout)
    for q in json.loads((Path(__file__).parent.parent / "eval/questions.json").read_text(encoding="utf-8")):
        result = retriever.rank(q["question"])
        assert browser[q["id"]]["bridges"] == result["bridges"], q["id"]
        assert browser[q["id"]]["ranked"] == top(result["scores"], 10), q["id"]
        assert browser[q["id"]]["plain"] == top(loaded[3].scores(q["question"]), 10), q["id"]
