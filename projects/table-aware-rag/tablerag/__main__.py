"""Ask your own PDFs from the command line.

python -m tablerag report.pdf "What was revenue in 2024?"
python -m tablerag folder/ "..." --reader claude
"""
import argparse
import tempfile
from pathlib import Path

from .context import table_context
from .index import Searcher, build, row_text
from .lookup import Lookup


def main():
    ap = argparse.ArgumentParser(prog="tablerag", description="Answer a question from the tables in PDFs.")
    ap.add_argument("pdf", help="a PDF or a folder of PDFs")
    ap.add_argument("question")
    ap.add_argument("--reader", choices=["lookup", "local", "claude"], default="lookup",
                    help="lookup reads the cell with no AI model (default); local and claude use an LLM")
    a = ap.parse_args()
    src = Path(a.pdf)
    if not src.exists():
        ap.error(f"{src} does not exist")
    with tempfile.TemporaryDirectory() as tmp:
        if src.is_file():
            Path(tmp, src.name).symlink_to(src.resolve())
            src = Path(tmp)
        ix = build(src)
    print(f"{len(ix['tables'])} tables found")
    if not ix["chunks"]:
        raise SystemExit("No text in this PDF. It may be a scan, which needs OCR first.")
    s = Searcher(ix["chunks"])
    ranked = s.rank(a.question)
    if a.reader != "lookup":
        from . import reader
        read = reader.LocalReader() if a.reader == "local" else reader.ClaudeReader()
        print(read(a.question, table_context(ix, ranked)))
        return
    hits = [ix["chunks"][i] for i in ranked]
    r = Lookup(ix["tables"], s.bm25).answer(a.question, [(h["table"], h["row"]) for h in hits if "table" in h])
    if not r or not r["sure"]:
        print("Not found in the tables." + (f" Closest cell: {r['answer']}" if r else ""))
        return
    t = ix["tables"][r["table"]]
    print(r["answer"])
    print(f"  {r['doc']}.pdf page {r['page']}: {t['caption']}")
    for i in dict.fromkeys(i for i, _ in r["cells"]):
        print("  " + row_text(t, t["rows"][i])[:300])


if __name__ == "__main__":
    main()
