"""Turn a follow-up question into one that makes sense without the conversation."""
import re

SYSTEM = """You rewrite the last question of a conversation so a search engine can understand it on its own.

Rules:
- Replace words like "it", "they", "that", "there" and "the same" with the thing they refer to.
- Add the topic of the conversation if the question leaves it out.
- If the question changes the subject or is already clear, repeat it unchanged.
- Never answer the question. Never add facts that the user did not ask about.
- Reply with the rewritten question only, on one line."""

EXAMPLES = """Conversation:
User: How long is a New Zealand passport valid?
Assistant: An adult passport is valid for 10 years.
Last question: what about for kids?
Rewritten: How long is a New Zealand passport valid for children?

Conversation:
User: What is a load balancer?
Assistant: It spreads traffic across several servers.
Last question: How do I reset my account password?
Rewritten: How do I reset my account password?
"""

MAX_WORDS = 60


def build_prompt(history: list[dict], question: str, turns: int = 3, reply_words: int = 60) -> str:
    """Keep the last few exchanges, and only the start of each reply, so prompts stay short."""
    lines = []
    for m in history[-2 * turns:]:
        words = m["content"].split()
        if m["role"] == "assistant" and len(words) > reply_words:
            words = words[:reply_words] + ["..."]
        lines.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {' '.join(words)}")
    return (f"{EXAMPLES}\nConversation:\n" + "\n".join(lines)
            + f"\nLast question: {question}\nRewritten:")


def _words(text: str) -> set[str]:
    """First five letters of each longer word: a rough stem, enough to spot shared vocabulary."""
    return {w[:5] for w in re.findall(r"\w{4,}", text.lower())}


def clean(raw: str, question: str, history: list[dict] = ()) -> str:
    """Use the model's first line, or fall back to the user's own words if it is unusable.

    Small models sometimes copy an example from the prompt. A rewrite that shares no words with
    the conversation is treated as that kind of mistake.
    """
    line = next((l.strip() for l in raw.splitlines() if l.strip()), "")
    line = re.sub(r"^(rewritten( question)?|standalone question|last question)\s*:\s*", "", line, flags=re.I)
    line = line.strip().strip('"“”').strip()
    if not line or len(line.split()) > MAX_WORDS:
        return question
    context = " ".join([question] + [m["content"] for m in history])
    return line if _words(line) & _words(context) else question


def rewrite(llm, history: list[dict], question: str) -> str:
    if not history:  # nothing to resolve on the first turn, so skip the model call
        return question
    return clean(llm.chat(SYSTEM, build_prompt(history, question), max_tokens=120), question, history)
