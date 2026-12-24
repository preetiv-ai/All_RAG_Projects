"""Model backends. Both take a fixed context and a question, and report tokens and timing."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .prompts import SYSTEM


@dataclass
class Reply:
    text: str
    context_tokens: int   # tokens in the system prompt and context
    question_tokens: int  # tokens in the question and the prompt's tail
    output_tokens: int
    context_seconds: float  # reading the context; 0.0 when it was already cached
    answer_seconds: float   # reading the question and writing the answer
    finished: bool = True   # False when the answer hit the length limit


class LocalModel:
    """A GGUF model on this machine through llama.cpp. Uses the ChatML format Qwen expects."""

    def __init__(self, path: str, n_ctx: int, threads: int | None = None):
        from llama_cpp import Llama

        self.name = re.sub(r"\.gguf$", "", path.split("/")[-1])
        self.llm = Llama(path, n_ctx=n_ctx, n_batch=1024, n_ubatch=1024,
                         n_threads=threads, verbose=False)
        self._cached_tokens: list[int] = []
        self._cached_state = None

    def _tokens(self, text: str) -> list[int]:
        return self.llm.tokenize(text.encode(), add_bos=False, special=True)

    def _read_context(self, tokens: list[int], keep: bool) -> float:
        if self._cached_state is not None and tokens == self._cached_tokens:
            self.llm.load_state(self._cached_state)
            return 0.0
        start = time.perf_counter()
        self.llm.reset()
        # reset() only rewinds the position. Clear the memory as well, because hybrid
        # models such as Qwen3.5 cannot overwrite the state left by earlier text.
        self.llm._ctx.kv_cache_clear()
        self.llm.eval(tokens)
        seconds = time.perf_counter() - start
        if keep:
            self._cached_tokens, self._cached_state = tokens, self.llm.save_state()
        return seconds

    def answer(self, context: str, question: str, cache: bool, max_tokens: int = 160) -> Reply:
        head = self._tokens(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{context}\n\n")
        tail = self._tokens(f"{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        context_seconds = self._read_context(head, keep=cache)
        start = time.perf_counter()
        self.llm.eval(tail)
        output: list[int] = []
        stop = {self.llm.token_eos(), *self._tokens("<|im_end|>")}
        while len(output) < max_tokens:
            token = self.llm.sample(temp=0.0, repeat_penalty=1.0)
            if token in stop:
                break
            output.append(token)
            self.llm.eval([token])
        text = self.llm.detokenize(output).decode("utf-8", errors="replace").strip()
        return Reply(text, len(head), len(tail), len(output), context_seconds,
                     time.perf_counter() - start, finished=len(output) < max_tokens)


class ClaudeModel:
    """Claude through the Anthropic API. The context is marked for prompt caching."""

    def __init__(self, model: str = "claude-opus-5-6", effort: str = "medium"):
        import anthropic

        self.name, self.effort = model, effort
        self.client = anthropic.Anthropic()

    def answer(self, context: str, question: str, cache: bool, max_tokens: int = 16000) -> Reply:
        document = {"type": "text", "text": context}
        if cache:
            document["cache_control"] = {"type": "ephemeral"}
        start = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": SYSTEM}, document],
            messages=[{"role": "user", "content": question}],
            output_config={"effort": self.effort},
            # If a safety filter declines a request, let the API retry on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        seconds = time.perf_counter() - start
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        usage = response.usage
        cached = (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)
        # The API bills the uncached remainder separately. Without caching that is everything.
        context_tokens = cached or usage.input_tokens
        question_tokens = usage.input_tokens if cached else 0
        return Reply(text, context_tokens, question_tokens, usage.output_tokens, 0.0, seconds,
                     finished=response.stop_reason == "end_turn")
