"""Code RAG: finds the function that answers a question about Flask's source code."""
from code_rag import answer, index
from code_rag.embed import Embedder
from code_rag.retriever import Retriever
from hub.sdk import PROJECTS, UserError, required

meta, chunks, vectors = index.load(PROJECTS / "code-rag/index")
retriever = Retriever(chunks, vectors, Embedder())


def run(inputs, ctx):
    question = required(inputs, "question", "Type a question first.")
    result = retriever.search(question, k=5)
    blocks = []
    if not result.answerable:
        text = (f"{meta['name']} has no code named {', '.join(result.unknown)}." if result.unknown
                else f"That does not look like a question about {meta['name']}'s code.")
        blocks.append({"type": "answer", "text": text + " These are the closest matches.", "tone": "warn"})
    sources = [c for c, _ in result.hits] + retriever.neighbours(result)
    if result.answerable and ctx.writer == "claude":
        ctx.status("Claude is reading the code")
        try:
            text = answer.ask_claude(question, sources, ctx.delta)
        except Exception as error:
            raise UserError(f"Claude could not answer: {error}") from error
    elif result.answerable and ctx.writer == "local":
        ctx.status("The local model is reading the code")
        text = ctx.local_llm().chat(answer.SYSTEM, answer.build_prompt(question, sources[:3])[:12000], 600)
    elif result.answerable:
        text = None
        blocks.append({"type": "answer", "text": answer.walkthrough(result, retriever.by_id)})
    else:
        text = None
    if text:
        blocks.append({"type": "answer", "text": text})
        checked = answer.check(text, sources)
        problems = checked.bad_citations + checked.unknown_names
        blocks.append({"type": "note", "tone": "good" if checked.ok else "warn", "text":
                       f"{checked.citations} citations point at real lines." if checked.ok else
                       ("Not found in the sources: " + ", ".join(problems) if problems else "The answer cites no lines, so check it against the code.")})
    blocks.append({"type": "sources", "title": "Source code", "code": True, "items": [
        {"title": c.qualname, "meta": f"{c.path}, lines {c.start} to {c.end}", "text": c.code} for c in sources]})
    return blocks
