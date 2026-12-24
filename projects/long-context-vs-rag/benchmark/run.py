"""Run the benchmark and save every answer.

    python -m benchmark.run --model path/to/model.gguf
    python -m benchmark.run --claude claude-opus-5-6
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import date
from pathlib import Path

from .document import CORPORA, DATA, chunk_corpus, load_text
from .grading import cited_sections, outcome
from .models import ClaudeModel, LocalModel
from .prompts import context_block, question_block
from .retrieval import EMBED_MODEL, HybridRetriever

RESULTS = Path(__file__).resolve().parent.parent / "results"


def record(question: dict, corpus: str, method: str, reply, retrieved=None) -> dict:
    row = {
        "id": question["id"], "corpus": corpus, "method": method,
        "answer": reply.text, "outcome": outcome(question, reply.text, reply.finished),
        "finished": reply.finished,
        "cited": sorted(cited_sections(reply.text)),
        "context_tokens": reply.context_tokens, "question_tokens": reply.question_tokens,
        "output_tokens": reply.output_tokens,
        "context_seconds": round(reply.context_seconds, 2),
        "answer_seconds": round(reply.answer_seconds, 2),
    }
    if retrieved is not None:
        row["retrieved"] = [{"act": c.act, "section": c.section} for c in retrieved]
        got = {c.section for c in retrieved if c.act == "Holidays Act 2003"}
        row["hit"] = set(question["sections"]) <= got if question["sections"] else None
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="path to a Qwen-style GGUF file")
    source.add_argument("--claude", metavar="MODEL_ID", help="a Claude model ID")
    parser.add_argument("--corpus", choices=[*CORPORA, "all"], default="all")
    parser.add_argument("--method", choices=["rag", "full", "all"], default="all")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))[:args.limit]
    corpora = list(CORPORA) if args.corpus == "all" else [args.corpus]
    methods = ["rag", "full"] if args.method == "all" else [args.method]

    if args.claude:
        model = ClaudeModel(args.claude)
    else:
        # About 4.4 characters per token, plus room for the question and answer.
        longest = max(len(load_text(c)) for c in corpora) if "full" in methods else 0
        model = LocalModel(args.model, n_ctx=max(8192, int(longest / 3.8) + 1024),
                           threads=args.threads)

    out = args.out or RESULTS / f"{model.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    meta = {"model": model.name, "embedding_model": EMBED_MODEL, "top_k": args.top_k,
            "date": date.today().isoformat(), "machine": platform.machine(),
            "backend": "claude" if args.claude else "llama.cpp"}

    for corpus in corpora:
        for method in methods:
            retriever = HybridRetriever(chunk_corpus(corpus)) if method == "rag" else None
            whole = context_block(load_text(corpus)) if method == "full" else ""
            for q in questions:
                if retriever:
                    found = retriever.search(q["question"], args.top_k)
                    context = context_block("\n\n".join(c.text for c in found))
                    reply = model.answer(context, question_block(q["question"]), cache=False)
                    row = record(q, corpus, method, reply, found)
                else:
                    reply = model.answer(whole, question_block(q["question"]), cache=True)
                    row = record(q, corpus, method, reply)
                rows.append(row)
                out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1,
                                          ensure_ascii=False), encoding="utf-8")
                print(f"{corpus:8} {method:4} {q['id']} {row['outcome']:7} "
                      f"{reply.context_seconds + reply.answer_seconds:6.1f}s  {reply.text[:110]!r}",
                      flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()
