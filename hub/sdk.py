"""What a Python backend gets: a context, a data folder, and one way to call a language model."""
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("HUB_DATA", ROOT / "data"))
MODELS = ROOT / "models"
PROJECTS = ROOT / "projects"


class UserError(Exception):
    """A problem to show to the person as it is written."""


def data_dir(name: str) -> Path:
    path = DATA / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def file_bytes(value) -> tuple[str, bytes] | None:
    """(name, content) of an uploaded file, or None."""
    if not value:
        return None
    return Path(value["name"]).name, base64.b64decode(value["data"])


def required(inputs: dict, name: str, message: str) -> str:
    text = str(inputs.get(name) or "").strip()
    if not text:
        raise UserError(message)
    return text


def read_js(path: Path):
    """The value in a `window.X = {...};` data file."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text.split("=", 1)[1].strip().rstrip(";").replace("<\\/", "</"))


class Context:
    def __init__(self, request: dict, send):
        self.writer = request.get("writer", "none")  # none | claude | local
        self.local = request.get("local") or {}      # {"url", "model"}
        self.history = request.get("history") or []
        self._send = send

    def status(self, text: str) -> None:
        self._send({"event": "status", "text": text})

    def delta(self, text: str) -> None:
        self._send({"event": "delta", "text": text})

    def local_llm(self) -> "LocalLLM":
        return LocalLLM(self.local["url"], self.local["model"])


class LocalLLM:
    """Any OpenAI-style chat server: Ollama, llama.cpp, LM Studio."""

    def __init__(self, url: str, model: str):
        self.url, self.name, self.model = url.rstrip("/"), model, model

    def complete(self, messages: list[dict], max_tokens: int = 500, schema: dict | None = None) -> str:
        if "qwen3" in self.model.lower() and messages[-1]["role"] == "user":
            messages = [*messages[:-1], {"role": "user", "content": messages[-1]["content"] + " /no_think"}]
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        try:
            try:
                text = self._post(body)
            except urllib.error.HTTPError as error:
                if not schema or error.code not in (400, 422, 500):
                    raise
                # llama-cpp-python only knows this older way to ask for a format.
                text = self._post(body | {"response_format": {"type": "json_object", "schema": schema}})
        except urllib.error.HTTPError as error:
            raise UserError(f"The local model answered with an error: {error.read().decode('utf-8', 'replace')[:300]}") from error
        except OSError as error:
            raise UserError(f"Could not reach the local model at {self.url}.") from error
        return text.split("</think>")[-1].strip()

    def _post(self, body: dict) -> str:
        request = urllib.request.Request(f"{self.url}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
        # The model is on this machine or network, so a proxy setting must not get in the way.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=600) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    def chat(self, system: str, user: str, max_tokens: int = 500) -> str:
        return self.complete([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens)
