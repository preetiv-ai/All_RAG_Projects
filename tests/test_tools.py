"""Runs every example of every tool through the real server. The first run downloads the models."""
import json
import base64

import pytest
from fastapi.testclient import TestClient

from hub.app import ROOT, app, manifests

TYPES = {"answer", "note", "sources", "table", "stats", "steps", "checks", "text", "bars"}
CASES = [(id, n) for id, m in manifests.items() for n in range(len(m["examples"]))]


@pytest.fixture(scope="module")
def client():
    with TestClient(app, base_url="http://localhost") as c:
        yield c


def ask(client, id, inputs, **more):
    reply = client.post(f"/api/solutions/{id}/run", json={"inputs": inputs, **more})
    assert reply.status_code == 200, reply.text
    return [json.loads(line) for line in reply.text.splitlines()]


@pytest.mark.parametrize("id,n", CASES)
def test_example(client, id, n):
    events = ask(client, id, manifests[id]["examples"][n]["inputs"])
    assert events[-1]["event"] == "result", events[-1]
    blocks = events[-1]["blocks"]
    assert blocks and all(b["type"] in TYPES for b in blocks)


def test_every_manifest_is_complete():
    for id, m in manifests.items():
        assert (ROOT / "projects" / m["project"]).is_dir()
        assert len(list((ROOT / "backends" / id).glob("adapter.*"))) == 1
        names = {f["name"] for f in m["fields"]} | {"action"}
        for example in m["examples"]:
            assert set(example["inputs"]) <= names, id


def test_errors_are_readable(client):
    assert ask(client, "code-rag", {})[-1] == {"event": "error", "message": "Type a question first."}
    assert "language model" in ask(client, "multi-hop-rag", {"question": "Something new?"})[-1]["message"]


def test_a_crash_only_stops_that_tool(client):
    from hub.app import backends
    ask(client, "streaming-rag-chat", {"question": "What is chunking?"})
    backends["streaming-rag-chat"].process.kill()
    assert ask(client, "code-rag", {"question": "How are cookies signed?"})[-1]["event"] == "result"
    ask(client, "streaming-rag-chat", {"question": "What is chunking?"})
    assert ask(client, "streaming-rag-chat", {"question": "What is chunking?"})[-1]["event"] == "result"


def test_uploads(client):
    def file(name, content):
        return {"name": name, "data": base64.b64encode(content).decode()}
    note = file("trip.md", b"# Trip\n\nThe ferry to Picton leaves at 8:15.\n\n## Food\n\nBring apples.")
    blocks = ask(client, "personal-second-brain", {"question": "When does the ferry leave?", "file": note})[-1]["blocks"]
    assert "8:15" in blocks[0]["text"]
    pdf = file("w.pdf", (ROOT / "projects/personal-second-brain/sample_notes/home/dishwasher-warranty.pdf").read_bytes())
    assert ask(client, "personal-second-brain", {"question": "How long is the warranty?", "file": pdf})[-1]["event"] == "result"
    assert ask(client, "table-aware-rag", {"question": "How long is the warranty?", "pdf": pdf})[-1]["event"] == "result"
    assert ask(client, "table-aware-rag", {"question": "x", "pdf": file("x.pdf", b"no")})[-1]["event"] == "error"


def test_requests_are_checked(client):
    assert client.post("/api/solutions/nope/run", json={"inputs": {}}).status_code == 404
    assert client.post("/api/solutions/fine-tuned-reranker/run", json={"inputs": {}, "writer": "claude"}).status_code == 400
    assert client.get("/api/solutions", headers={"host": "evil.example"}).status_code == 400
    assert client.post("/api/solutions/streaming-rag-chat/run", content='{"inputs":{}}', headers={"content-type": "text/plain"}).status_code == 422
    assert client.get("/../README.md").status_code == 404
