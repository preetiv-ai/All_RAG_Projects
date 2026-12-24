import json
from types import SimpleNamespace as NS

from faqbot.answer import RULES, generate, matches
from faqbot.chunk import MAX_WORDS, chunk_pages
from faqbot.index import ROOT, WEB
from faqbot.ingest import load_saved
from faqbot.law import parse_law
from faqbot.retrieve import expand, fuse, tokens

LAW = """Test Act
 Part 1 — Preliminary
1 Title
This Act is the Test Act.
2 Who may apply
A person may apply if—
1 of the following applies:
they are over 18.
2AABA Exemptions
None.
 Schedule 1 — People exempt
1
Diplomats.
 Part 12 — Repeals
9 Old things
Gone.
"""


def test_law_sections_and_stop():
    s = parse_law(LAW, "Section", stop_at="Part 12 —")
    assert [x["heading"] for x in s] == ["Section 1: Title", "Section 2: Who may apply", "Section 2AABA: Exemptions", "Schedule 1: People exempt"]
    assert "1 of the following applies:" in s[1]["text"]


def test_saved_page_is_read(tmp_path):
    (tmp_path / "a.html").write_text(
        '<link rel="canonical" href="https://www.immigration.govt.nz/visas/x/"><nav>Menu here</nav>'
        "<main><h1>X Visa :: Immigration New Zealand</h1><h2>Cost</h2><p>From $100.</p>"
        "<ul><li>Pay <a href='/p'>online</a>.</li></ul></main>"
    )
    (tmp_path / "b.html").write_text("<main><p>No address in this one.</p></main>")
    pages = list(load_saved(tmp_path))
    assert len(pages) == 1
    assert pages[0]["title"] == "X Visa"
    assert pages[0]["sections"] == [{"heading": "Cost", "text": "From $100.\n- Pay online."}]


def test_chunks_are_bounded_and_marked():
    text = "\n".join(["one two three four five six seven eight nine ten"] * 40)
    c = chunk_pages([{"url": "u", "title": "t", "fetched": "d", "sections": [{"heading": "h", "text": text}]}])
    assert all(len(x["text"].split()) <= MAX_WORDS for x in c)
    assert c[0]["heading"] == "h"


def test_fuse_rewards_agreement():
    assert fuse([1, 2, 3], [2, 4])[0] == 2


def test_query_words():
    assert tokens("Do I need visas?") == ["need", "visa"]
    assert "electronic travel authority" in expand("How long is an NZeTA valid?")


def test_notices():
    assert matches("Should I apply for residence?", RULES["advice_patterns"])
    assert matches("Will my visa be approved?", RULES["advice_patterns"])
    assert not matches("Which countries are visa waiver countries?", RULES["advice_patterns"])
    assert matches("How much is a visitor visa?", RULES["gap_patterns"])


def test_every_passage_has_an_official_link():
    for c in json.loads(WEB.read_text())["chunks"]:
        assert c["url"].startswith("https://") and ".govt.nz/" in c["url"] and c["fetched"]


class FakeClaude:
    def __init__(self, msg):
        self.beta = NS(messages=NS(create=self.create))
        self.msg = msg

    def create(self, **kw):
        self.sent = kw
        return self.msg


P = [{"title": "A", "heading": "h", "url": "https://x", "fetched": "d", "text": "t"}] * 2


def test_citation_numbers_follow_first_use():
    blocks = [
        NS(type="text", text="One.", citations=[NS(document_index=1)]),
        NS(type="text", text=" Two.", citations=[NS(document_index=0), NS(document_index=1)]),
    ]
    fake = FakeClaude(NS(stop_reason="end_turn", content=blocks))
    text, used = generate("q", P, fake)
    assert text == "One. [1] Two. [2] [1]" and used == [1, 0]
    assert all(d["citations"]["enabled"] for d in fake.sent["messages"][0]["content"][:-1])


def test_refusal_gives_not_found():
    text, used = generate("q", P, FakeClaude(NS(stop_reason="refusal", content=[])))
    assert text == RULES["not_found"] and used == []
