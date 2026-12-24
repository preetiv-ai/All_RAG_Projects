import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from qrag.data import split_of
from qrag.llm import LocalLLM
from qrag.metrics import hit, paired_gain, recall, rr
from qrag.retrieve import rrf
from qrag.rewrite import build_prompt, clean, rewrite

HISTORY = [{"role": "user", "content": "How old is the moon?"},
           {"role": "assistant", "content": "The moon is about 4.5 billion years old."}]


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, system, user, max_tokens=400):
        self.prompts.append(user)
        return self.reply


def test_metrics():
    ranked = list("abcdefgh")
    assert hit(ranked, {"e"}) == 1 and hit(ranked, {"f"}) == 0
    assert recall(ranked, {"a", "f"}) == 0.5
    assert rr(ranked, {"c", "d"}) == pytest.approx(1 / 3) and rr(ranked, {"z"}) == 0


def test_paired_gain_counts_wins_and_resamples_conversations():
    g = paired_gain([0, 0, 1, 1], [1, 1, 1, 0], ["a", "a", "b", "b"])
    assert g["gain"] == 0.25 and (g["wins"], g["losses"]) == (2, 1)
    assert g["low"] <= g["gain"] <= g["high"]
    # Every question improves equally, so there is no uncertainty to report.
    same = paired_gain(np.zeros(6), np.ones(6), list("aabbcc"))
    assert same["low"] == same["high"] == 1


def test_rrf_prefers_passages_found_by_both():
    assert rrf([[1, 2, 3], [4, 2, 5]])[0] == 2
    assert sorted(rrf([[1, 2], []])) == [1, 2]


def test_first_turn_makes_no_model_call():
    llm = FakeLLM("something else")
    assert rewrite(llm, [], "How old is the moon?") == "How old is the moon?"
    assert llm.prompts == []


def test_follow_up_is_rewritten_with_history():
    llm = FakeLLM('Rewritten: "How far away is the moon?"')
    assert rewrite(llm, HISTORY, "how far is it?") == "How far away is the moon?"
    assert "4.5 billion" in llm.prompts[0] and "how far is it?" in llm.prompts[0]


@pytest.mark.parametrize("raw", ["", "  \n ", "moon " * 80, "How do I reset my account password?"])
def test_unusable_rewrites_fall_back_to_the_question(raw):
    assert clean(raw, "how far is it?", HISTORY) == "how far is it?"


def test_prompt_shortens_long_replies():
    long = HISTORY[:1] + [{"role": "assistant", "content": "word " * 500}]
    assert build_prompt(long, "and?").count("word") < 70


def test_turns_of_a_conversation_share_a_split():
    assert split_of("abc") == split_of("abc")
    assert {split_of(str(i)) for i in range(50)} == {"dev", "test"}


def test_local_backend_request():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))), path=self.path)
            body = json.dumps({"choices": [{"message": {"content": " hi "}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert LocalLLM("m", f"http://127.0.0.1:{server.server_port}/").chat("s", "u") == "hi"
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/chat/completions" and seen["temperature"] == 0
    assert [m["role"] for m in seen["messages"]] == ["system", "user"]
