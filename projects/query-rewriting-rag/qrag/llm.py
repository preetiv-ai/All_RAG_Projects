"""One `chat` function over two backends: a local model server, or the Claude API."""
import os

import requests

CLAUDE_MODEL = "claude-opus-5-6"


class LocalLLM:
    """Any server with an OpenAI-style chat endpoint, such as Ollama or llama.cpp's llama-server."""

    def __init__(self, model=None, url=None):
        self.name = model or os.environ.get("LOCAL_LLM_MODEL", "qwen2.5:1.5b")
        self.url = (url or os.environ.get("LOCAL_LLM_URL", "http://localhost:11434")).rstrip("/")

    def chat(self, system: str, user: str, max_tokens: int = 400) -> str:
        r = requests.post(f"{self.url}/v1/chat/completions", timeout=300, json={
            "model": self.name, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


class ClaudeLLM:
    def __init__(self, model=None):
        import anthropic  # only needed for this backend
        self.name = model or CLAUDE_MODEL
        self.client = anthropic.Anthropic()

    def chat(self, system: str, user: str, max_tokens: int = 400) -> str:
        # Claude's thinking counts towards max_tokens, so leave room beyond the visible answer.
        r = self.client.beta.messages.create(
            model=self.name, max_tokens=max_tokens + 8000, system=system,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": user}])
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"Claude gave no usable answer: {r.stop_reason}")
        return "".join(b.text for b in r.content if b.type == "text").strip()


def get_llm(backend: str, model=None):
    return {"local": LocalLLM, "claude": ClaudeLLM}[backend](model)
