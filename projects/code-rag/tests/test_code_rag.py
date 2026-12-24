from pathlib import Path

import pytest

from code_rag import answer, index
from code_rag.chunker import chunk_repo
from code_rag.retriever import Result, Retriever
from code_rag.text import tokenize

SAMPLE = '''\
import typing as t


@t.overload
def area(x: int) -> int: ...
def area(x):
    """Area of a square."""
    return multiply(x, x)


def multiply(a, b):
    if a is None:
        raise ValueError("no a")
    return a * b


class Base:
    """A base."""

    size = 1

    def grow(self):
        return self.helper()

    def helper(self):
        return {}.get("x")


class Child(Base):
    @property
    def big(self):
        return self.grow()

    def get(self):
        return area(self.size)
'''


@pytest.fixture
def repo(tmp_path: Path):
    (tmp_path / "shapes.py").write_text(SAMPLE)
    (tmp_path / "broken.py").write_text("def oops(:\n")
    return {c.qualname: c for c in chunk_repo(tmp_path)}


def test_one_chunk_per_function_with_exact_lines(repo):
    lines = SAMPLE.splitlines()
    for c in repo.values():
        if c.kind in ("function", "method"):
            assert c.code == "\n".join(lines[c.start - 1 : c.end])
    assert repo["Child.big"].code.lstrip().startswith("@property")


def test_overload_stubs_are_skipped(repo):
    assert "multiply" in repo["area"].code


def test_class_chunk_is_an_outline(repo):
    code = repo["Base"].code
    assert "size = 1" in code and "def grow(self): ..." in code
    assert "return self.helper()" not in code


def test_call_links(repo):
    assert repo["area"].calls == ["shapes.py::multiply"]
    assert repo["multiply"].callers == ["shapes.py::area"]
    assert repo["Child.big"].calls == ["shapes.py::Base.grow"], "should follow inheritance"
    assert repo["Child.get"].callers == [], "{}.get() must not link to Child.get"
    assert repo["multiply"].raises == ["ValueError"]


def test_tokenizer_splits_identifiers():
    assert tokenize("get_cookie_name") == ["get_cookie_name", "get", "cooki", "nam"]
    assert "securecookiesession" in tokenize("SecureCookieSession")
    assert tokenize("cookies") == tokenize("cookie")
    assert tokenize("queries") == tokenize("query")


@pytest.fixture(scope="module")
def flask():
    _, chunks, vectors = index.load(Path(__file__).parent.parent / "index")
    return Retriever(chunks, vectors)


def test_index_is_consistent(flask):
    ids = set(flask.by_id)
    assert len(ids) == len(flask.chunks) == len(flask.vectors)
    for c in flask.chunks:
        assert set(c.calls) | set(c.callers) <= ids
        for target in c.calls:
            assert c.id in flask.by_id[target].callers


@pytest.mark.parametrize(
    "question, expected",
    [
        ("explain url_for", "Flask.url_for"),
        ("What does `Config.from_file` do?", "Config.from_file"),
        ("explain jsonify", "jsonify"),
        ("how does dispatch_request() work", "Flask.dispatch_request"),
    ],
)
def test_named_function_comes_first(flask, question, expected):
    assert flask.search(question, mode="symbol+bm25").hits[0][0].qualname == expected


def test_unknown_name_is_not_answerable(flask):
    result = flask.search("explain quicksort_partition", mode="symbol+bm25")
    assert result.unknown == ["quicksort_partition"] and not result.answerable


def test_ordinary_words_are_not_treated_as_names(flask):
    assert flask.symbol("how do I run my app")[1] == []


def test_neighbours_are_one_call_away(flask):
    result = flask.search("explain wsgi_app", k=1, mode="symbol+bm25")
    names = {c.qualname for c in flask.neighbours(result)}
    assert "Flask.full_dispatch_request" in names


def test_check_accepts_a_grounded_answer(repo):
    src = [repo["multiply"]]
    ok = answer.check(f"`multiply` returns `a * b` [S1 L{src[0].end}].", src)
    assert ok.ok and ok.citations == 1


def test_check_catches_made_up_lines_and_names(repo):
    src = [repo["multiply"]]
    bad = answer.check("It uses `numpy.dot` [S1 L900-905] and [S7].", src)
    assert bad.bad_citations == ["[S1 L900-905]", "[S7]"]
    assert bad.unknown_names == ["numpy.dot"]
    assert not answer.check("No citations here.", src).ok


def test_prompt_shows_real_line_numbers(repo):
    c = repo["multiply"]
    assert f"{c.start:>5}  def multiply(a, b):" in answer.build_prompt("q", [c])


def test_walkthrough_needs_no_model(repo):
    by_id = {c.id: c for c in repo.values()}
    text = answer.walkthrough(Result("q", [(repo["multiply"], 1.0)]), by_id)
    assert "Called by: `area`" in text and "`ValueError`" in text


def test_claude_request_and_answer(repo):
    """The real SDK against a local stand-in for the API."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    anthropic = pytest.importorskip("anthropic")
    seen = {}
    events = [
        {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": "Multiplies [S1 L11]."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for e in events:
                self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = anthropic.Anthropic(api_key="x", base_url=f"http://127.0.0.1:{server.server_port}")
    streamed = []
    text = answer.ask_claude("what?", [repo["multiply"]], streamed.append, client)
    server.shutdown()
    assert text == "Multiplies [S1 L11]." == "".join(streamed)
    assert "def multiply" in seen["messages"][0]["content"]
    assert seen["fallbacks"] == "default" and seen["output_config"] == {"effort": "medium"}
