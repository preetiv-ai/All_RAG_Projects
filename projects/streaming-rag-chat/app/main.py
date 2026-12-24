"""FastAPI server: one streaming endpoint, plus the chat page.

Run:  uvicorn app.main:app --reload
"""

import os
import time
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .generators import ClaudeGenerator, DemoGenerator
from .retriever import Retriever, load_chunks, search_query

ROOT = Path(__file__).resolve().parent.parent
HISTORY_TURNS = 6

retriever = Retriever(load_chunks(Path(os.getenv("DOCS_DIR", ROOT / "docs"))))


def choose_generator() -> ClaudeGenerator | DemoGenerator:
    mode = os.getenv("RAG_MODE", "auto")
    has_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
    if mode == "claude" or (mode == "auto" and has_key):
        return ClaudeGenerator()
    return DemoGenerator(retriever)


generator = choose_generator()
app = FastAPI(title="Streaming RAG chat")


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(min_length=1, max_length=20_000)]


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000)]
    history: Annotated[list[Turn], Field(max_length=200)] = []


@app.get("/api/health")
def health() -> dict[str, str | int]:
    return {"mode": generator.mode, "model": generator.model, "passages": len(retriever.chunks)}


@app.post("/api/chat", response_class=EventSourceResponse)
async def chat(request: ChatRequest) -> AsyncIterable[ServerSentEvent]:
    """Send `sources`, then many `token` events, then one `done` or `error`."""
    started = time.perf_counter()
    earlier = [t.content for t in request.history if t.role == "user"]
    query = search_query(request.question, earlier)
    results = retriever.search(query)
    yield ServerSentEvent(
        event="sources",
        data={
            "took_ms": round((time.perf_counter() - started) * 1000, 2),
            "query": query,
            "sources": [
                {"n": n, "title": c.title, "section": c.section, "text": c.text, "score": round(score, 2)}
                for n, (c, score) in enumerate(results, 1)
            ],
        },
    )
    history = [t.model_dump() for t in request.history[-HISTORY_TURNS * 2 :]]
    async for event, data in generator.stream(request.question, [c for c, _ in results], history):
        yield ServerSentEvent(event=event, data=data)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
