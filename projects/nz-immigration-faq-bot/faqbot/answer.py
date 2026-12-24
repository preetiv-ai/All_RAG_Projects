"""Ask a question from the command line: python -m faqbot.answer "your question" """
import json
import re
import sys

import anthropic

from .index import ROOT
from .retrieve import Retriever

RULES = json.loads((ROOT / "docs" / "data" / "rules.json").read_text())
PROMPT = (ROOT / "docs" / "data" / "system_prompt.txt").read_text()
MODEL = "claude-opus-5-6"


def matches(q, patterns):
    return any(re.search(p, q, re.I) for p in patterns)


def documents(passages):
    return [
        {
            "type": "document",
            "title": f"{p['title']} - {p['heading']}" if p["heading"] else p["title"],
            "context": f"Page {p['url']}, copied {p['fetched']}",
            "source": {"type": "text", "media_type": "text/plain", "data": p["text"]},
            "citations": {"enabled": True},
        }
        for p in passages
    ]


def generate(q, passages, client=None):
    """Returns (answer text with [n] markers, list of cited passage positions)."""
    client = client or anthropic.Anthropic()
    msg = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=PROMPT,
        messages=[{"role": "user", "content": [*documents(passages), {"type": "text", "text": q}]}],
    )
    if msg.stop_reason == "refusal":
        return RULES["not_found"], []
    text, used = "", []
    for b in msg.content:
        if b.type != "text":
            continue
        text += b.text
        for i in dict.fromkeys(c.document_index for c in b.citations or []):
            if i not in used:
                used.append(i)
            text += f" [{used.index(i) + 1}]"
    return text, used


def main():
    q = " ".join(sys.argv[1:]).strip()
    if not q:
        raise SystemExit('Usage: python -m faqbot.answer "your question"')
    passages = [p for p in Retriever().search(q) if p["score"] >= RULES["min_score"]]
    if matches(q, RULES["advice_patterns"]):
        print(f"{RULES['advice_notice']} {RULES['advice_link']['url']}\n")
    if matches(q, RULES["gap_patterns"]):
        print(f"{RULES['gap_notice']} {RULES['not_found_link']['url']}\n")
    if not passages:
        print(RULES["not_found"], RULES["not_found_link"]["url"])
    else:
        text, used = generate(q, passages)
        print(text, "\n")
        for n, i in enumerate(used, 1):
            print(f"[{n}] {passages[i]['title']}: {passages[i]['url']} (copied {passages[i]['fetched']})")
    print(f"\n{RULES['disclaimer']}")


if __name__ == "__main__":
    main()
