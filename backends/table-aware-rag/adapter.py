"""Table-Aware RAG: finds the cell in a PDF table that answers a question."""
import tempfile
from functools import lru_cache
from pathlib import Path

from hub.sdk import PROJECTS, UserError, file_bytes, required
from tablerag.context import PROMPT, table_context
from tablerag.index import Searcher, build, load, row_text
from tablerag.lookup import Lookup


class Library:
    def __init__(self, index):
        self.index = index
        self.search = Searcher(index["chunks"])
        self.lookup = Lookup(index["tables"], self.search.bm25)


@lru_cache(1)
def built_in():
    return Library(load(PROJECTS / "table-aware-rag/data/index.json"))


@lru_cache(4)
def uploaded(name, content):
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, name).write_bytes(content)
        try:
            index = build(folder)
        except Exception as error:
            raise UserError(f"That PDF could not be read: {error}") from error
    if not index["chunks"]:
        raise UserError("There is no text in that PDF. It may be a scan, which needs text recognition (OCR) first.")
    return Library(index)


def run(inputs, ctx):
    question = required(inputs, "question", "Type a question first.")
    file = file_bytes(inputs.get("pdf"))
    if file:
        if not file[0].lower().endswith(".pdf"):
            raise UserError("Choose a PDF file.")
        ctx.status("Finding the tables in your PDF")
    library = uploaded(*file) if file else built_in()
    tables, chunks = library.index["tables"], library.index["chunks"]
    ranked = library.search.rank(question)
    blocks = []

    if ctx.writer != "none":
        ctx.status("The model is reading the tables")
        context = table_context(library.index, ranked)
        if ctx.writer == "claude":
            from tablerag.reader import ClaudeReader
            text = ClaudeReader()(question, context)
        else:
            text = ctx.local_llm().complete([{"role": "user", "content": PROMPT.format(context=context, question=question)}], 60)
        blocks.append({"type": "answer", "label": "The model's answer", "text": text})

    hits = [chunks[i] for i in ranked]
    found = library.lookup.answer(question, [(h["table"], h["row"]) for h in hits if "table" in h])
    if not found or not found["sure"]:
        text = "Not found in the tables." + (f" The closest cell says {found['answer']}." if found else "")
        blocks.append({"type": "answer", "label": "Read straight from a table", "text": text, "tone": "warn"})
        if not found:
            return blocks
    else:
        blocks.append({"type": "answer", "label": "Read straight from a table", "text": found["answer"]})
    table = tables[found["table"]]
    first = max(0, min(r for r, _ in found["cells"]) - 6)
    rows = table["rows"][first:first + 14]
    blocks.append({
        "type": "table", "title": f"{found['doc']}.pdf, page {found['page']}: {table['caption']}",
        "columns": [h.replace(" > ", ", ") for h in table["headers"]],
        "rows": [[f"{r['group'].replace(' > ', ', ')}: {r['label']}" if r["group"] else r["label"], *r["values"]] for r in rows],
        "highlight": [[r - first, c + 1] for r, c in found["cells"]],
        "note": f"{len(rows)} of {len(table['rows'])} rows shown." if len(rows) < len(table["rows"]) else "",
    })
    others = [t for t in dict.fromkeys(h["table"] for h in hits if "table" in h) if t != found["table"]][:3]
    if others:
        blocks.append({"type": "sources", "title": "Other tables that came close", "items": [
            {"title": tables[t]["caption"] or "Table without a title", "meta": f"{tables[t]['doc']}.pdf, page {tables[t]['page']}",
             "text": row_text(tables[t], tables[t]["rows"][next(h["row"] for h in hits if h.get("table") == t)])} for t in others]})
    return blocks
