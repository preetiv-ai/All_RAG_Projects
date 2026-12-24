"""Server tests. No API key or network needed."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import httpx2
import pytest
import uvicorn

from app import main
from app.generators import NOT_COVERED, ClaudeGenerator, DemoGenerator
from app.retriever import chunk_document, search_query


def parse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n") if not line.startswith(":"))
        if fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


class FakeClaude(ThreadingHTTPServer):
    """Speaks the Claude streaming format on localhost, so the real SDK is exercised."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.words, self.pause, self.end = ["Hello", " there [1]."], 0.0, "end_turn"
        self.status, self.request, self.sent = 200, None, 0
        self.hung_up = threading.Event()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        s = self.server
        s.request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        s.sent = 0
        self.send_response(s.status)
        if s.status != 200:
            body = json.dumps({"type": "error", "error": {"type": "authentication_error", "message": "no"}}).encode()
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        usage = {"input_tokens": 50, "output_tokens": 1}
        message = {"id": "msg_1", "type": "message", "role": "assistant", "model": s.request["model"],
                   "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}
        try:
            self.event("message_start", message=message)
            self.event("content_block_start", index=0, content_block={"type": "text", "text": ""})
            for word in s.words:
                self.event("content_block_delta", index=0, delta={"type": "text_delta", "text": word})
                s.sent += 1
                time.sleep(s.pause)
            if s.end == "fail":
                self.event("error", error={"type": "overloaded_error", "message": "busy"})
                return
            self.event("content_block_stop", index=0)
            self.event("message_delta", delta={"stop_reason": s.end, "stop_sequence": None}, usage={"output_tokens": 7})
            self.event("message_stop")
        except OSError:
            s.hung_up.set()

    def event(self, kind, **data):
        self.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode())
        self.wfile.flush()


@pytest.fixture(scope="session")
def url():
    server = uvicorn.Server(uvicorn.Config(main.app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(5)


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setattr(main, "generator", DemoGenerator(main.retriever, delay=0.01))


@pytest.fixture
def claude(monkeypatch):
    fake = FakeClaude()
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    client = anthropic.AsyncAnthropic(
        api_key="test", base_url=f"http://127.0.0.1:{fake.server_port}", max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(trust_env=False),
    )
    monkeypatch.setattr(main, "generator", ClaudeGenerator(client))
    yield fake
    fake.shutdown()
    fake.server_close()


def ask(url, question, history=()):
    response = httpx2.post(f"{url}/api/chat", json={"question": question, "history": list(history)}, trust_env=False)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse(response.text)


def text_of(events):
    return "".join(d["text"] for e, d in events if e == "token")


def test_event_order(url, demo):
    events = ask(url, "Why use SSE instead of WebSockets?")
    kinds = [e for e, _ in events]
    assert kinds[0] == "sources" and kinds[-1] == "done"
    assert set(kinds[1:-1]) == {"token"}
    assert events[0][1]["sources"][0]["section"] == "SSE compared with WebSockets"
    assert "[1]" in text_of(events)


def test_tokens_arrive_over_time(url, demo):
    """A buffered response would deliver everything at once."""
    arrivals = []
    with httpx2.stream("POST", f"{url}/api/chat", json={"question": "What is hybrid search?"}, trust_env=False) as r:
        for line in r.iter_lines():
            if line.startswith("event: token"):
                arrivals.append(time.perf_counter())
    assert arrivals[-1] - arrivals[0] > 0.01 * len(arrivals) * 0.5


@pytest.mark.parametrize("question, section", [
    ("How big should my chunks be?", "Choosing a chunk size"),
    ("What does BM25 reward?", "What BM25 scores"),
    ("Does the stop button save money?", "The stop button"),
    ("Can retrieved text attack the model?", "Prompt injection"),
    ("What is reciprocal rank fusion?", "Hybrid search"),
])
def test_finds_the_right_passage(question, section):
    assert section in [c.section for c, _ in main.retriever.search(question)][:3]


@pytest.mark.parametrize("question", [
    "Who won the 2023 Rugby World Cup?", "What is the capital of France?", "???", "best pizza in Auckland",
])
def test_question_outside_the_documents(url, demo, question):
    events = ask(url, question)
    assert events[0][1]["sources"] == []
    assert text_of(events) == NOT_COVERED


def test_follow_up_uses_the_previous_question():
    assert search_query("Why is that?", ["What is TTFT?"]) == "What is TTFT? Why is that?"
    assert search_query("What is hybrid search?", ["What is TTFT?"]) == "What is hybrid search?"


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_rejects_bad_questions(url, question):
    assert httpx2.post(f"{url}/api/chat", json={"question": question}, trust_env=False).status_code == 422


def test_chunking():
    text = "# Title\nIntro.\n\n## One\n" + "\n\n".join(["word " * 100] * 5) + "\n\n## Two\nEnd."
    chunks = chunk_document("file", text)
    assert [(c.title, c.section) for c in chunks] == [
        ("Title", ""), ("Title", "One"), ("Title", "One"), ("Title", "One"), ("Title", "Two")]
    assert chunk_document("notes", "No heading.")[0].title == "notes"


def test_claude_request_and_answer(url, claude):
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    events = ask(url, "What is hybrid search?", history)
    assert text_of(events) == "Hello there [1]."
    assert events[-1] == ("done", {"stop_reason": "end_turn", "model": "claude-opus-5-6",
                                   "input_tokens": 50, "output_tokens": 7})
    sent = claude.request
    assert sent["stream"] is True and sent["fallbacks"] == "default"
    assert sent["messages"][:2] == history
    assert 'passage number="1"' in sent["messages"][-1]["content"]
    assert "Hybrid search" in sent["messages"][-1]["content"]


def test_claude_fails_halfway(url, claude):
    claude.end = "fail"
    events = ask(url, "What is hybrid search?")
    assert text_of(events) == "Hello there [1]."
    assert events[-1][0] == "error" and "overloaded_error" in events[-1][1]["message"]


def test_claude_refusal_and_bad_key(url, claude):
    claude.end = "refusal"
    assert ask(url, "What is hybrid search?")[-1] == ("error", {"message": "Claude declined to answer this question."})
    claude.status = 401
    assert "API key" in ask(url, "What is hybrid search?")[-1][1]["message"]


def test_stop_closes_the_claude_request(url, claude):
    """Leaving early must reach Claude, or the unread answer is still paid for."""
    claude.words, claude.pause = [" word"] * 500, 0.02
    with httpx2.stream("POST", f"{url}/api/chat", json={"question": "What is hybrid search?"}, trust_env=False) as r:
        for line in r.iter_lines():
            if line.startswith("event: token"):
                break
    assert claude.hung_up.wait(5)
    assert claude.sent < 250
