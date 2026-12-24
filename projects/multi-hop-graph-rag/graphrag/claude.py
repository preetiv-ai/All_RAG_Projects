"""Optional Claude calls. Nothing here runs unless you pass --claude.

Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile. If a safety check declines a request, the
API retries it on its recommended fallback model (`fallbacks="default"`). Claude Opus 5.6 needs 30-day data retention.
"""
MODEL = "claude-opus-5-6"
OPTIONS = {"model": MODEL, "max_tokens": 16000, "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

ANSWER_SYSTEM = (
    "Answer the question using only the numbered passages from the Kubernetes documentation. "
    "Cite the passages you use as [1], [2]. The question may need facts from more than one passage: join them. "
    "If the passages do not contain the answer, say so. Keep it to a short paragraph."
)


def client():
    import anthropic
    return anthropic.Anthropic()


def answer(question, passages, api=None):
    context = "\n\n".join(f'<passage number="{i}" title="{p["title"]}: {p["heading"]}">\n{p["text"]}\n</passage>'
                          for i, p in enumerate(passages, 1))
    response = (api or client()).beta.messages.create(
        **OPTIONS, output_config={"effort": "low"}, system=ANSWER_SYSTEM,
        messages=[{"role": "user", "content": f"{context}\n\nQuestion: {question}"}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Claude gave no usable answer: {response.stop_reason}")
    return "".join(b.text for b in response.content if b.type == "text").strip()
