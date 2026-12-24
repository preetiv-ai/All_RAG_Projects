"""Same questions, same LLM, same context size. Only the way the PDF was read differs.

Usage: reader_eval.py dev|test|all [--reader local|claude|none] [--shard i/n]
`none` skips the LLM and reports retrieval only.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from lookup_eval import get_index, questions, right  # noqa: E402
from tablerag.context import plain_context, table_context  # noqa: E402
from tablerag.index import Embedder, Searcher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=["dev", "test", "all"])
ap.add_argument("--reader", default="local")
ap.add_argument("--threads", type=int)
ap.add_argument("--shard", default="0/1")
a = ap.parse_args()
k, n = map(int, a.shard.split("/"))

ix, emb = get_index(), Embedder(ROOT / "models/minilm")
arms = {"plain": (Searcher(ix["plain"], emb), lambda r: plain_context(ix["plain"], r)),
        "table": (Searcher(ix["chunks"], emb), lambda r: table_context(ix, r))}
todo = []
for q in questions(a.which)[k::n]:
    todo.append((q, {name: (r := s.rank(q["question"], 40), ctx(r)) for name, (s, ctx) in arms.items()}))

reader = None
if a.reader == "local":
    from tablerag.reader import LocalReader
    reader = LocalReader(ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf", a.threads)
elif a.reader == "claude":
    from tablerag.reader import ClaudeReader
    reader = ClaudeReader()

rows = []
for q, found in todo:
    row = {"id": q["id"], "doc": q["doc"], "kind": q["kind"]}
    for name, (ranked, text) in found.items():
        s = arms[name][0]
        row[name] = {"top1_doc": s.chunks[ranked[0]]["doc"] == q["doc"], "doc_in_context": f"[{q['doc']} page" in text,
                     "chars": len(text)}
        if reader:
            out = reader(q["question"], text)
            row[name].update(answer=out, correct=right(out, q["answers"]))
    rows.append(row)
    print(row["id"], *(f"{m}: {row[m].get('answer', '')[:50]!r} {row[m].get('correct', '')}" for m in arms), flush=True)
out = ROOT / f"data/reader-{a.which}-{a.reader}-{k}of{n}.json"
out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
for m in arms:
    line = {f: f"{sum(r[m][f] for r in rows)}/{len(rows)}" for f in ("top1_doc", "doc_in_context", "correct") if f in rows[0][m]}
    print(m, line, "mean chars", sum(r[m]["chars"] for r in rows) // len(rows))
