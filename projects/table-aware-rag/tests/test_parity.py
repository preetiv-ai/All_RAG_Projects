"""The browser engine must give the same answer, cell and table as the Python one."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from tablerag.index import Searcher, load  # noqa: E402
from tablerag.lookup import Lookup  # noqa: E402

JS = """
const fs = require('fs'); globalThis.window = {};
eval(fs.readFileSync(process.argv[1], 'utf8'));
const { Engine } = require(process.argv[2]);
const e = new Engine(window.DATA);
const qs = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(qs.map(q => { const a = e.ask(q); return a && [a.answer, a.table, a.cells, a.sure]; })));
"""
EXTRA = ["Who won the 2011 Rugby World Cup?", "How tall is Mount Cook?", "Which country has the lowest rate?",
         "difference between 2005 and 2006", "", "???"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_matches_python():
    ix = load(ROOT / "data/index.json")
    s = Searcher(ix["chunks"])
    look = Lookup(ix["tables"], s.bm25)
    qs = [q["question"] for q in json.loads((ROOT / "eval/questions.json").read_text())] + EXTRA
    want = []
    for q in qs:
        hits = [ix["chunks"][i] for i in s.rank(q)]
        a = look.answer(q, [(h["table"], h["row"]) for h in hits if "table" in h])
        want.append(a and [a["answer"], a["table"], a["cells"], a["sure"]])
    out = subprocess.run(["node", "-e", JS, str(ROOT / "docs/data.js"), str(ROOT / "docs/engine.js")],
                         input=json.dumps(qs), capture_output=True, text=True, check=True).stdout
    got = json.loads(out)
    diff = [(q, w, g) for q, w, g in zip(qs, want, got) if w != g]
    assert not diff, diff[:3]
