"""Compare multi-hop RAG with ordinary RAG on the labelled questions.

    python -m multihop.evaluate --llm local --split test --workers 4

Ordinary RAG runs twice: with k passages, and with as many passages as multi-hop used
on that question. The second run shows whether hopping helps, or just reading more.
"""

import argparse
import json
import re
import string
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .llm import LLMError, make_llm
from .pipeline import Result, answer_multi_hop, answer_single_hop, resolve
from .retriever import DATA, Retriever, load_corpus

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "multihop"
METHODS = ["single", "single_same_budget", "multi"]


def normalize(text: str) -> list[str]:
    """Standard SQuAD/MuSiQue answer normalisation."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def f1(prediction: str, gold: str) -> float:
    p, g = normalize(prediction), normalize(gold)
    same = sum((Counter(p) & Counter(g)).values())
    return 2 * same / (len(p) + len(g)) if same else 0.0


def score(result: Result, question: dict) -> dict:
    gold = {s["passage"] for s in question["gold_steps"]}
    return {
        "exact": float(any(normalize(result.answer) == normalize(a) for a in question["answers"])),
        "f1": max(f1(result.answer, a) for a in question["answers"]),
        "all_evidence": float(gold <= result.retrieved),
        "evidence_recall": len(gold & result.retrieved) / len(gold),
        "answered": float(bool(result.answer)),
        "passages": len(result.retrieved),
    }


def perfect_plan_evidence(question: dict, retriever: Retriever, k: int) -> float:
    """Retrieval ceiling: use the dataset's own lookups and correct intermediate answers."""
    answers, found = [], set()
    for step in question["gold_steps"]:
        found |= {p.id for p in retriever.search(resolve(step["question"], answers), k)}
        answers.append(step["answer"])
    return float({s["passage"] for s in question["gold_steps"]} <= found)


def run_question(question: dict, retriever: Retriever, llm, k: int) -> dict:
    text = question["question"]

    def attempt(call):
        try:
            return call()
        except LLMError as error:
            print(f"{question['id']}: {error}", file=sys.stderr)
            return Result(text, "")

    multi = attempt(lambda: answer_multi_hop(text, retriever, llm, k))
    budget = max(len(multi.retrieved), k)
    results = {
        "single": attempt(lambda: answer_single_hop(text, retriever, llm, k)),
        "single_same_budget": attempt(lambda: answer_single_hop(text, retriever, llm, budget)),
        "multi": multi,
    }
    return {
        "id": question["id"], "hops": question["hops"],
        "perfect_plan_all_evidence": perfect_plan_evidence(question, retriever, k),
        "scores": {m: score(r, question) for m, r in results.items()},
        "runs": {m: r.to_dict() for m, r in results.items()},
    }


def summarize(rows: list[dict]) -> dict:
    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 4)

    def block(subset):
        out = {m: {key: mean(r["scores"][m][key] for r in subset) for key in subset[0]["scores"][m]} for m in METHODS}
        out["perfect_plan_all_evidence"] = mean(r["perfect_plan_all_evidence"] for r in subset)
        return {"questions": len(subset), **out}

    hops = sorted({r["hops"] for r in rows})
    return {"overall": block(rows), "by_hops": {str(h): block([r for r in rows if r["hops"] == h]) for h in hops}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", choices=["claude", "local"], default="claude")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--split", choices=["dev", "test", "spare"], default="dev")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name", help="output file name in eval/multihop/")
    args = parser.parse_args()

    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    questions = [q for q in questions if q["split"] == args.split][: args.limit]
    retriever, llm = Retriever(load_corpus(), args.retriever), make_llm(args.llm)

    out = RESULTS / f"{args.name or f'{args.split}-{args.llm}-{args.retriever}'}.json"
    out.parent.mkdir(exist_ok=True)
    partial = out.with_suffix(".partial.jsonl")  # finished questions, so an interrupted run can continue
    done = {}
    if partial.exists():
        done = {row["id"]: row for row in map(json.loads, partial.read_text(encoding="utf-8").splitlines())}

    todo = [q for q in questions if q["id"] not in done]
    with ThreadPoolExecutor(args.workers) as pool, partial.open("a", encoding="utf-8") as log:
        for row in pool.map(lambda q: run_question(q, retriever, llm, args.k), todo):
            done[row["id"]] = row
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"{len(done)}/{len(questions)}", row["id"],
                  {m: row["scores"][m]["exact"] for m in METHODS}, file=sys.stderr, flush=True)
    rows = [done[q["id"]] for q in questions]

    config = {"llm": args.llm, "model": llm.model, "retriever": args.retriever,
              "split": args.split, "k": args.k}
    summary = {"config": config, **summarize(rows)}
    out.write_text(json.dumps({**summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.unlink()
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
