"""Streaming RAG chat: passes the project's own token stream straight to the page."""
from app.generators import SYSTEM, ClaudeGenerator, DemoGenerator, build_prompt
from app.retriever import Retriever, load_chunks, search_query
from hub.sdk import PROJECTS, UserError, required

retriever = Retriever(load_chunks(PROJECTS / "streaming-rag-chat/docs"))


async def run(inputs, ctx):
    question = required(inputs, "question", "Type a question first.")
    query = search_query(question, [t["content"] for t in ctx.history if t["role"] == "user"])
    results = [c for c, _ in retriever.search(query)]
    text = ""
    if ctx.writer == "local":
        ctx.status("The local model is writing")
        text = ctx.local_llm().chat(SYSTEM, build_prompt(question, results), 400)
    else:
        generator = ClaudeGenerator() if ctx.writer == "claude" else DemoGenerator(retriever)
        async for event, data in generator.stream(question, results, ctx.history[-12:]):
            if event == "token":
                text += data["text"]
                ctx.delta(data["text"])
            elif event == "error":
                raise UserError(data["message"])
    blocks = [{"type": "answer", "text": text}]
    if results:
        blocks.append({"type": "sources", "title": "Passages used", "closed": True,
                       "items": [{"title": f"{c.title}: {c.section}", "text": c.text} for c in results]})
    return blocks
