"""One prompt for both pipelines, so the only difference is which text the model is given."""

NOT_FOUND = "NOT IN DOCUMENT"

SYSTEM = f"""You answer questions about the New Zealand Holidays Act 2003, using only the text provided.
Rules:
- Answer directly in one to three short sentences. Answer every part of the question.
- End with the section numbers you used, like [s 16].
- If the text does not contain the answer, reply with exactly: {NOT_FOUND}"""


def context_block(text: str) -> str:
    return f"<text>\n{text}\n</text>"


def question_block(question: str) -> str:
    return f"Question: {question}"
