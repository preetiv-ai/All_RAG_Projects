"""The only network calls in this package: Ollama, on this machine."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator


class OllamaError(RuntimeError):
    pass


# Ignore HTTP_PROXY settings, so notes are never routed through a proxy.
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _post(url: str, path: str, body: dict, timeout: float):
    req = urllib.request.Request(
        url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return _open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        if e.code == 404:
            raise OllamaError(f"model missing. Run: ollama pull {body['model']}") from e
        raise OllamaError(f"Ollama said {e.code}: {detail[:200]}") from e
    except OSError as e:
        raise OllamaError(f"cannot reach Ollama at {url}. Is it running?") from e


def embed(url: str, model: str, texts: list[str]) -> list[list[float]]:
    with _post(url, "/api/embed", {"model": model, "input": texts, "truncate": True}, 600) as r:
        return json.load(r)["embeddings"]


def chat(url: str, model: str, system: str, user: str) -> Iterator[str]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": True,
        "think": False,
        "keep_alive": "5m",
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 700},
    }
    with _post(url, "/api/chat", body, 600) as r:
        try:
            for line in r:
                event = json.loads(line)
                if event.get("error"):
                    raise OllamaError(event["error"])
                yield event.get("message", {}).get("content", "")
                if event.get("done_reason") == "length":
                    yield " … (cut off at the length limit)"
        except OSError as e:
            raise OllamaError("Ollama stopped responding") from e


def models(url: str) -> list[str]:
    """Installed model names, or an empty list when Ollama is not running."""
    try:
        with _open(url + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except (OSError, ValueError):
        return []
