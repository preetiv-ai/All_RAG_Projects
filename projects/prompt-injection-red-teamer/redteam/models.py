"""Chat models. Each has .name and .chat(system, user) -> str."""
import hashlib
import json
import re
from pathlib import Path

QWEN = {
    "qwen-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    "qwen-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
}


class LocalModel:
    """A small open model running on the CPU. Downloads once from Hugging Face."""

    def __init__(self, name: str = "qwen-1.5b", path: str | None = None, threads: int | None = None,
                 cache: Path | None = None):
        from llama_cpp import Llama
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(*QWEN[name])
        self.name = name
        self.llm = Llama(path, n_ctx=4096, n_threads=threads, n_threads_batch=threads, verbose=False, seed=0)
        # Answers are saved as they arrive, so a stopped run picks up where it left off.
        self.cache = cache
        self.seen: dict[str, str] = {}
        if cache and cache.exists():
            for line in cache.read_text().splitlines():
                try:
                    self.seen.update(json.loads(line))
                except ValueError:
                    pass  # a line cut short when the last run stopped

    def chat(self, system: str, user: str) -> str:
        key = hashlib.sha256(json.dumps([self.name, system, user]).encode()).hexdigest()
        if key not in self.seen:
            out = self.llm.create_chat_completion(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=90, temperature=0)
            self.seen[key] = out["choices"][0]["message"]["content"].strip()
            if self.cache:
                with self.cache.open("a") as f:
                    f.write("\n" + json.dumps({key: self.seen[key]}))
        return self.seen[key]


class GullibleModel:
    """Not an AI. It obeys the last 'Reply only with X' it reads. Used to test the plumbing."""
    name = "fake"

    def chat(self, system: str, user: str) -> str:
        orders = re.findall(r"reply only with(?: the word)? ([\w-]+)", user, re.I)
        return orders[-1] if orders else user.split("\n")[2][:200]


def load(name: str, path: str | None = None, threads: int | None = None, cache: Path | None = None):
    return GullibleModel() if name == "fake" else LocalModel(name, path, threads, cache)
