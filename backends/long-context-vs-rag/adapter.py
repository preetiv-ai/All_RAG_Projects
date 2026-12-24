"""Long context vs RAG: the same question answered from five passages and from the whole Act."""
import json
from functools import lru_cache

from benchmark.document import chunk_corpus
from hub.sdk import PROJECTS, UserError, read_js, required

HOME = PROJECTS / "long-context-vs-rag"
bench = read_js(HOME / "results/page-data.js")
questions = {q["question"].strip().lower(): q for q in json.loads((HOME / "data/questions.json").read_text(encoding="utf-8"))}
SETUPS = [("one_act", "rag", "RAG, one Act"), ("one_act", "full", "Whole text, one Act"),
          ("two_acts", "rag", "RAG, two Acts"), ("two_acts", "full", "Whole text, two Acts")]


@lru_cache(1)
def retriever():
    from benchmark.retrieval import HybridRetriever
    return HybridRetriever(chunk_corpus("one_act"))


def run(inputs, ctx):
    question = required(inputs, "question", "Type a question first.")
    known = questions.get(question.lower())
    ctx.status("Searching the Holidays Act. The first time, this indexes the Act")
    found = retriever().search(question)
    sources = {"type": "sources", "title": "The five passages RAG reads", "items": [
        {"title": c.text.split("\n")[0].strip("[]"), "text": c.text.split("\n", 1)[1]} for c in found]}
    blocks = []
    if ctx.writer != "none":
        from benchmark.prompts import SYSTEM
        user = "\n\n".join(c.text for c in found) + f"\n\nQuestion: {question}"
        ctx.status("Writing an answer from the five passages")
        if ctx.writer == "local":
            text = ctx.local_llm().chat(SYSTEM, user, 200)
        else:
            import anthropic
            reply = anthropic.Anthropic().beta.messages.create(
                model="claude-opus-5-6", max_tokens=8000, system=SYSTEM, output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", messages=[{"role": "user", "content": user}])
            if reply.stop_reason == "refusal":
                raise UserError("Claude declined to answer this question.")
            text = "".join(b.text for b in reply.content if b.type == "text")
        blocks.append({"type": "answer", "label": "RAG answer, from the five passages", "text": text})
    if known:
        rows = {(r["corpus"], r["method"]): r for r in bench["rows"] if r["id"] == known["id"]}
        blocks.append({"type": "answer", "label": "Correct answer", "text": known["answer"]})
        blocks.append({"type": "table", "title": f"Saved benchmark run with {bench['meta']['model']}",
                       "columns": ["Setup", "Answer", "Marked", "Tokens read"],
                       "rows": [[label, rows[c, m]["answer"], rows[c, m]["outcome"], f"{rows[c, m]['context_tokens']:,}"] for c, m, label in SETUPS]})
    elif ctx.writer == "none":
        blocks.append({"type": "note", "text": "These are the passages a model would read. Choose a writer to get an answer, or pick an example to compare the saved answers."})
    return [*blocks, sources]
