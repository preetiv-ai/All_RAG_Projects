"""GraphRAG: walks a graph of Kubernetes concepts to reach passages that plain search misses."""
from graphrag.cli import best_sentence
from graphrag.evaluate import load_all
from graphrag.retrieve import GraphRetriever, top
from hub.sdk import UserError, required

chunks, graph, linker, bm25, _ = load_all(dense=False)
retriever = GraphRetriever(bm25, graph, linker, bm25)


def name(entity):
    return graph["entities"][entity]["name"]


def passages(question, ranked, via):
    return [{"title": f"{chunks[c]['title']}: {chunks[c]['heading']}", "url": chunks[c]["url"],
             "meta": f"Reached through {name(via[c])}" if c in via else "",
             "highlight": best_sentence(question, chunks[c]["text"], bm25, name(via[c]) if c in via else ""),
             "text": chunks[c]["text"]} for c in ranked]


def run(inputs, ctx):
    question = required(inputs, "question", "Type a question first.")
    result = retriever.rank(question)
    ranked = top(result["scores"], 5)
    if not ranked:
        raise UserError("Nothing in the Kubernetes documentation matches those words.")
    plain = top(bm25.scores(question), 5)
    blocks = []
    if ctx.writer != "none":
        ctx.status("The model is reading the passages")
        from graphrag.claude import ANSWER_SYSTEM, answer
        found = [chunks[c] for c in ranked]
        if ctx.writer == "claude":
            text = answer(question, found)
        else:
            context = "\n\n".join(f"[{i}] {p['title']}: {p['heading']}\n{p['text']}" for i, p in enumerate(found, 1))
            text = ctx.local_llm().chat(ANSWER_SYSTEM, f"{context}\n\nQuestion: {question}", 300)
        blocks.append({"type": "answer", "text": text})
    blocks.append({"type": "stats", "items": [
        {"label": "Concepts you named", "value": ", ".join(map(name, result["entities"])) or "None"},
        {"label": "Bridges found by the graph", "value": ", ".join(map(name, result["bridges"])) or "None"},
        {"label": "New passages against plain search", "value": f"{len(set(ranked) - set(plain))} of {len(ranked)}"}]})
    blocks.append({"type": "sources", "title": "Passages found with the graph", "items": passages(question, ranked, result["via"])})
    blocks.append({"type": "sources", "title": "Passages from plain keyword search", "closed": True, "items": passages(question, plain, {})})
    return blocks
