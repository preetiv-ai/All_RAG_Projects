"""Two interchangeable models. Each takes a prompt and a JSON schema and returns a dict.

claude  Claude through the Anthropic SDK (needs an API key or `ant auth login`)
local   any llama.cpp server on this machine, free and offline
"""

import json
import os
import urllib.request


class LLMError(RuntimeError):
    """The model gave no usable output."""


class Claude:
    def __init__(self, model: str | None = None):
        import anthropic

        self.model = model or os.environ.get("MULTIHOP_MODEL", "claude-opus-5-6")
        self.client = anthropic.Anthropic()

    def ask(self, system: str, user: str, schema: dict, turns: list[tuple[str, str]] = ()) -> dict:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=_messages(user, turns),
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            # If a safety classifier declines, the API retries on another model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason != "end_turn":
            raise LLMError(f"Claude stopped with {response.stop_reason}")
        return _parse("".join(b.text for b in response.content if b.type == "text"))


class Local:
    def __init__(self, url: str | None = None):
        self.url = (url or os.environ.get("MULTIHOP_LOCAL_URL", "http://localhost:8080")).rstrip("/")
        with urllib.request.urlopen(f"{self.url}/v1/models", timeout=10) as response:
            self.model = json.load(response)["data"][0]["id"]

    def ask(self, system: str, user: str, schema: dict, turns: list[tuple[str, str]] = ()) -> dict:
        body = {
            "messages": [{"role": "system", "content": system}, *_messages(user, turns)],
            "temperature": 0,
            "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
        }
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return _parse(json.load(response)["choices"][0]["message"]["content"])


def _messages(user: str, turns) -> list[dict]:
    pairs = [({"role": "user", "content": u}, {"role": "assistant", "content": a}) for u, a in turns]
    return [message for pair in pairs for message in pair] + [{"role": "user", "content": user}]


def _parse(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMError(f"model returned invalid JSON: {text[:200]!r}") from error


def make_llm(name: str):
    return {"claude": Claude, "local": Local}[name]()
