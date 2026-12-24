"""The ask page, for this computer only."""
from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import ollama
from .ask import ask
from .config import REPO, Config
from .db import connect
from .vectors import pending


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(cfg: Config) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Stops another website from reaching this server under its own domain name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/api/status")
    def status() -> dict:
        con = connect(cfg.db_path)
        try:
            files = con.execute("SELECT COUNT(*) FROM files WHERE status='indexed' AND primary_id IS NULL").fetchone()[0]
            waiting = pending(con, cfg)
        finally:
            con.close()
        have = ollama.models(cfg.ollama_url)
        installed = {m.removesuffix(":latest") for m in have}
        missing = [m for m in (cfg.embed_model, cfg.chat_model) if m.removesuffix(":latest") not in installed]
        return {"local": True, "files": files, "waiting": waiting, "ollama": bool(have),
                "missing_models": missing, "chat_model": cfg.chat_model}

    @app.post("/api/ask")
    def post_ask(q: Question) -> StreamingResponse:
        def lines():
            con = connect(cfg.db_path, any_thread=True)
            try:
                for event in ask(con, cfg, q.question):
                    yield json.dumps(event) + "\n"
            finally:
                con.close()
        return StreamingResponse(lines(), media_type="application/x-ndjson")

    # Only the page itself is served. config.toml and data/ are not reachable.
    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(REPO / "index.html")

    app.mount("/web", StaticFiles(directory=REPO / "web"))
    return app


def serve(cfg: Config, port: int) -> None:
    import uvicorn
    print(f"Open http://127.0.0.1:{port}  (Ctrl+C stops it)")
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=port, log_level="warning")
