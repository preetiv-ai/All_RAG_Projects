"""LLM readers. Both take the same prompt, so only the context differs between arms."""
import urllib.request
from pathlib import Path

from .context import PROMPT

GGUF = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"


class LocalReader:
    """Qwen2.5-1.5B-Instruct on the CPU through llama-cpp-python. Free, about 1.1 GB to download once."""

    def __init__(self, path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf", threads=None):
        from llama_cpp import Llama
        if not Path(path).exists():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GGUF, path)
        self.llm = Llama(model_path=str(path), n_ctx=4096, n_threads=threads, verbose=False, seed=0)

    def __call__(self, question, context):
        out = self.llm.create_chat_completion(
            [{"role": "user", "content": PROMPT.format(context=context, question=question)}],
            temperature=0, max_tokens=60)
        return out["choices"][0]["message"]["content"].strip()


class ClaudeReader:
    """Claude through the official SDK. Needs `ant auth login` or ANTHROPIC_API_KEY, and costs money."""

    def __init__(self, model="claude-opus-5-6"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    def __call__(self, question, context):
        msg = self.client.beta.messages.create(
            model=self.model, max_tokens=4000, output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}])
        if msg.stop_reason == "refusal":
            return "not found"
        return "".join(b.text for b in msg.content if b.type == "text").strip()
