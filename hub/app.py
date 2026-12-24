"""The gateway: serves the page, lists the tools and passes each request to that tool's own process."""
import asyncio
import json
import os
import shutil
import sys
import urllib.request
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent.parent
LINE_LIMIT = 64 * 1024 * 1024
MAX_REQUEST = 50 * 1024 * 1024
TIMEOUT = int(os.environ.get("HUB_TIMEOUT", 900))  # seconds without any event


def load_manifests() -> dict[str, dict]:
    found = [json.loads(p.read_text(encoding="utf-8")) | {"id": p.parent.name}
             for p in (ROOT / "backends").glob("*/manifest.json")]
    return {m["id"]: m for m in sorted(found, key=lambda m: m["order"])}


class Backend:
    """One tool's process. It starts on first use and handles one request at a time."""

    def __init__(self, manifest: dict):
        self.id = manifest["id"]
        self.script = ROOT / "backends" / self.id
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start(self) -> None:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "TOKENIZERS_PARALLELISM": "false"}
        env.setdefault("HF_HUB_DISABLE_XET", "1")  # some networks block Hugging Face's Xet servers
        if (self.script / "adapter.mjs").exists():
            node = shutil.which("node")
            if not node:
                raise HTTPException(503, "This tool needs Node.js 22 or later. Install it from nodejs.org, then start the app again.")
            command = [node, str(ROOT / "hub" / "worker.mjs"), self.id]
        else:
            command = [sys.executable, "-m", "hub.worker", self.id]
        self.process = await asyncio.create_subprocess_exec(
            *command, cwd=ROOT, env=env, limit=LINE_LIMIT,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)

    def stop(self) -> None:
        if self.running:
            self.process.kill()
        self.process = None

    async def run(self, request: dict) -> AsyncIterator[dict]:
        if self.lock.locked():
            yield {"event": "status", "text": "Waiting for an earlier request to this tool"}
        async with self.lock:
            finished = False
            try:
                if not self.running:
                    await self.start()
                self.process.stdin.write(json.dumps(request).encode() + b"\n")
                await self.process.stdin.drain()
                while not finished:
                    line = await asyncio.wait_for(self.process.stdout.readline(), TIMEOUT)
                    if not line:
                        yield {"event": "error", "message": "This tool stopped unexpectedly. The other tools are not affected. Try again to restart it."}
                        return
                    event = json.loads(line)
                    finished = event["event"] in ("result", "error")
                    yield event
            except TimeoutError:
                yield {"event": "error", "message": "This tool took too long, so it was stopped."}
            except HTTPException as error:
                finished = True
                yield {"event": "error", "message": error.detail}
            except (BrokenPipeError, ConnectionResetError):
                yield {"event": "error", "message": "This tool stopped unexpectedly. Try again to restart it."}
            finally:
                # Also reached when the person presses Stop: the leftover work must not leak into the next answer.
                if not finished:
                    self.stop()


manifests = load_manifests()
backends = {id: Backend(m) for id, m in manifests.items()}


def find_local_model() -> dict | None:
    """A chat model on an OpenAI-style server such as Ollama, or None."""
    url = os.environ.get("LOCAL_LLM_URL", "http://localhost:11434").rstrip("/")
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/v1/models", timeout=2) as response:
            names = [m["id"] for m in json.load(response).get("data") or []]
    except (OSError, ValueError):
        return None
    wanted = os.environ.get("LOCAL_LLM_MODEL")
    chat = [n for n in names if "embed" not in n.lower()]
    model = wanted or (chat[0] if chat else None)
    return {"url": url, "model": model} if model else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    for backend in backends.values():
        backend.stop()


app = FastAPI(title="RAG projects", lifespan=lifespan)
# Stops other websites from reaching this server under their own domain name.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=os.environ.get(
    "HUB_ALLOWED_HOSTS", "127.0.0.1,localhost,*.app.github.dev").split(","))


class RunRequest(BaseModel):
    inputs: dict[str, Any]
    writer: Literal["none", "claude", "local"] = "none"
    history: list[dict[str, str]] = Field(default=[], max_length=40)


@app.get("/api/solutions")
async def solutions() -> dict:
    local = await asyncio.to_thread(find_local_model)
    return {
        "solutions": [m | {"running": backends[id].running} for id, m in manifests.items()],
        "writers": {"claude": bool(os.environ.get("ANTHROPIC_API_KEY")), "local": local and local["model"]},
    }


@app.post("/api/solutions/{id}/run")
async def run(id: str, body: RunRequest) -> StreamingResponse:
    if id not in manifests:
        raise HTTPException(404, "There is no tool with that name.")
    if body.writer != "none" and body.writer not in manifests[id].get("writers", []):
        raise HTTPException(400, "This tool cannot use that writer.")
    request = body.model_dump()
    if len(json.dumps(request)) > MAX_REQUEST:
        raise HTTPException(413, "That file is too large.")
    if body.writer == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(400, "Claude is not set up. Set ANTHROPIC_API_KEY and start the app again.")
    if body.writer == "local":
        request["local"] = await asyncio.to_thread(find_local_model)
        if not request["local"]:
            raise HTTPException(400, "No local model is running.")

    async def lines():
        events = backends[id].run(request)
        try:
            async for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            await events.aclose()
    return StreamingResponse(lines(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
