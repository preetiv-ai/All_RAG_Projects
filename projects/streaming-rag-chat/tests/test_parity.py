"""The browser code: its search must match the server's, and its parser must handle split reads."""

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from app import main
from app.generators import quote_answer
from app.retriever import search_query

WEB = Path(__file__).resolve().parent.parent / "web"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")

QUESTIONS = [
    "Why use SSE instead of WebSockets?", "What is time to first token?", "How big should my chunks be?",
    "What does BM25 reward?", "How is RAG different from fine-tuning?", "tokens arrive all at once",
    "Who won the 2023 Rugby World Cup?", "kei te pēhea koe", "???", "What is Hit@k?", "snake_case k1 b",
    "Why is that?",
]


def node(script: str, data: object = None) -> object:
    script = f"const data = JSON.parse(await new Response(process.stdin).text());\n{script}"
    result = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(data),
                            capture_output=True, text=True, cwd=WEB, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_corpus_is_up_to_date():
    corpus = json.loads((WEB / "corpus.json").read_text(encoding="utf-8"))
    assert corpus == [asdict(c) for c in main.retriever.chunks], "Run python scripts/build_demo.py"


def test_search_and_quotes_match():
    earlier = ["What is hybrid search?"]
    browser = node("""
        import { readFileSync } from "node:fs";
        import { Retriever, searchQuery, quoteAnswer } from "./rag.js";
        const r = new Retriever(JSON.parse(readFileSync("corpus.json", "utf8")));
        console.log(JSON.stringify(data.questions.map((q) => {
          const p = r.search(searchQuery(q, data.earlier));
          return [p.map((c) => [c.section, c.score.toFixed(6)]), quoteAnswer(q, p, r)];
        })));""", {"questions": QUESTIONS, "earlier": earlier})
    for question, result in zip(QUESTIONS, browser, strict=True):
        found = main.retriever.search(search_query(question, earlier))
        passages = [c for c, _ in found]
        assert result == [[[c.section, f"{s:.6f}"] for c, s in found],
                          quote_answer(question, passages, main.retriever)], question


def test_parser_handles_every_split():
    """Cut the bytes at every position, including inside a character and inside \\r\\n."""
    wire = ': ping\r\n\r\nevent: token\r\ndata: {"text": "Māori 🥝"}\r\n\r\nevent: done\ndata: {"a":\ndata: 1}\n\nevent: token\ndata: {"cut'
    bad = node("""
        import { readEvents } from "./sse.js";
        const bytes = new TextEncoder().encode(data);
        const want = JSON.stringify([["token", { text: "Māori 🥝" }], ["done", { a: 1 }]]);
        const bad = [];
        for (let cut = 0; cut <= bytes.length; cut++) {
          const body = new ReadableStream({ start(c) { c.enqueue(bytes.slice(0, cut)); c.enqueue(bytes.slice(cut)); c.close(); } });
          const got = [];
          for await (const e of readEvents(body)) got.push([e.type, e.data]);
          if (JSON.stringify(got) !== want) bad.push([cut, got]);
        }
        console.log(JSON.stringify(bad));""", wire)
    assert bad == []


def test_markdown_is_safe():
    html = node("""
        import { render } from "./markdown.js";
        console.log(JSON.stringify(data.map((t) => render(t, 2))));""", [
        "<img src=x onerror=alert(1)> **bold** `a<b`", "See [1], [2, 1] and [9].", "- one\n- two\n\n```js\nx < 1", "1. a\n2. b"])
    assert html[0] == "<p>&#60;img src=x onerror=alert(1)&#62; <strong>bold</strong> <code>a&#60;b</code></p>"
    assert html[1].count("<button") == 3 and "[9]" in html[1]
    assert html[2] == "<ul><li>one</li><li>two</li></ul><pre><code>x &#60; 1</code></pre>"
    assert html[3].startswith('<ol start="1">')
