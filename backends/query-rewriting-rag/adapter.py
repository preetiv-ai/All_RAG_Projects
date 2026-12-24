"""Query-Rewriting RAG: turns a follow-up into a full question before searching."""
import os
from functools import lru_cache

from hub.sdk import PROJECTS, UserError, data_dir, read_js, required

os.environ.setdefault("QRAG_DATA", str(data_dir("query-rewriting-rag")))
from qrag.data import DOMAINS  # noqa: E402
from qrag.rewrite import rewrite  # noqa: E402

saved = read_js(PROJECTS / "query-rewriting-rag/docs/data.js")
by_question = {(q["d"], q["q"].strip().lower()): q for q in saved["questions"]}


@lru_cache(2)
def retriever(domain):
    from qrag.retrieve import Retriever
    return Retriever(domain)


def replay(row):
    def items(ids):
        return [{"title": saved["passages"][i]["t"] or "Untitled passage", "text": saved["passages"][i]["s"],
                 "meta": "Marked relevant by a person" if i in row["ok"] else ""} for i in ids]
    return [
        {"type": "note", "text": "This is a saved run by a small local model (Qwen2.5 1.5B), not a new one."},
        {"type": "stats", "items": [{"label": "You typed", "value": row["q"]}, {"label": "Rewritten as", "value": row["r"]},
                                    {"label": "A person would write", "value": row["h"]}]},
        {"type": "sources", "title": "Found with the rewritten question", "items": items(row["b"])},
        {"type": "sources", "title": "Found with the message as typed", "closed": True, "items": items(row["a"])}]


def run(inputs, ctx):
    question = required(inputs, "question", "Type the follow-up question first.")
    domain = inputs.get("domain") or "govt"
    if domain not in DOMAINS:
        raise UserError("Choose a topic from the list.")
    row = by_question.get((domain, question.lower()))
    if ctx.writer == "none":
        if not row:
            raise UserError("Rewriting a new question needs a language model. Choose one under \"Answers written by\", or pick an example to replay a saved run.")
        return replay(row)
    before, reply = str(inputs.get("previous") or "").strip(), str(inputs.get("reply") or "").strip()
    history = ([{"role": "user", "content": before}] if before else []) + ([{"role": "assistant", "content": reply}] if before and reply else [])
    ctx.status(f"Loading {DOMAINS[domain]}. The first time, this downloads and indexes up to 45 MB")
    search = retriever(domain)
    if ctx.writer == "claude":
        from qrag.llm import ClaudeLLM
        llm = ClaudeLLM()
    else:
        llm = ctx.local_llm()
    ctx.status("Rewriting the question")
    query = rewrite(llm, history, question)
    found = search.search([query, question])["hybrid"]

    def items(ids):
        return [{"title": search.passages[i]["title"] or "Untitled passage", "url": search.passages[i]["url"],
                 "text": search.passages[i]["text"][:1500]} for i in ids[:5]]
    from ask import ANSWER
    ctx.status("Writing the answer")
    context = "\n\n".join(f"[{n}] {p['title']}\n{p['text']}" for n, p in enumerate(items(found[0]), 1))
    text = llm.chat(ANSWER, f"Passages:\n{context}\n\nQuestion: {query}")
    return [{"type": "answer", "text": text},
            {"type": "stats", "items": [{"label": "You typed", "value": question}, {"label": "Searched for", "value": query}]},
            {"type": "sources", "title": "Found with the rewritten question", "items": items(found[0])},
            {"type": "sources", "title": "Found with the message as typed", "closed": True, "items": items(found[1])}]
