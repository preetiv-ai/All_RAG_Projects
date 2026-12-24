"""The browser search must give the same results as the Python search."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from code_rag import answer, index
from code_rag.retriever import Retriever

ROOT = Path(__file__).parent.parent

SCRIPT = """
import {readFileSync} from "node:fs";
const rag = await import(process.argv[1]);
const dir = process.argv[2], cases = JSON.parse(readFileSync(0, "utf8"));
const {chunks} = JSON.parse(readFileSync(dir + "/chunks.json", "utf8"));
const raw = readFileSync(dir + "/vectors.i8");
const r = new rag.Retriever(chunks, new Int8Array(raw.buffer, raw.byteOffset, raw.length));
console.log(JSON.stringify(cases.map(([q, v]) => {
  const s = r.search(q, v);
  const src = [...s.hits.map(h => h.chunk), ...r.neighbours(s)];
  return [src.map(c => c.id), s.answerable, s.unknown, rag.buildPrompt(q, src)];
})));
"""


class Fixed:
    """Stands in for the embedding model, which is not needed for this test."""

    def __init__(self, vectors):
        self.vectors = vectors

    def query(self, text):
        return self.vectors[text]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_matches_python():
    _, chunks, vectors = index.load(ROOT / "index")
    questions = json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))
    texts = [q[1] for q in questions["dev"] + questions["test"]] + questions["off_topic_test"]
    rng = np.random.default_rng(0)
    fake = {}
    for i, t in enumerate(texts):  # realistic vectors: near some chunk, plus noise
        v = vectors[(i * 37) % len(chunks)] + rng.normal(0, 0.05, vectors.shape[1])
        fake[t] = (v / np.linalg.norm(v)).astype(np.float32)
    r = Retriever(chunks, vectors, Fixed(fake))

    out = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, (ROOT / "web/rag.js").as_uri(),
         str(ROOT / "index")],
        input=json.dumps([[t, fake[t].tolist()] for t in texts]),
        capture_output=True, text=True, check=True, encoding="utf-8",
    )
    for text, (ids, answerable, unknown, prompt) in zip(texts, json.loads(out.stdout)):
        s = r.search(text)
        sources = [c for c, _ in s.hits] + r.neighbours(s)
        assert ids == [c.id for c in sources], text
        assert (answerable, unknown) == (s.answerable, s.unknown), text
        assert prompt == answer.build_prompt(text, sources)


def test_same_instructions_in_both():
    js = (ROOT / "web/rag.js").read_text(encoding="utf-8")
    assert f"SYSTEM = `{answer.SYSTEM}`" in js
