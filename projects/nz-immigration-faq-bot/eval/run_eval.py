"""Score each retrieval strategy on eval/questions.json.

python -m eval.run_eval   writes eval/results.json
"""
import json
import statistics as st

from faqbot.index import ROOT
from faqbot.retrieve import Retriever, expand


def rank_of(chunks, ids, want):
    for n, i in enumerate(ids, 1):
        if any(chunks[i]["heading"].startswith(w) for w in want):
            return n
    return None


def main():
    items = json.loads((ROOT / "eval" / "questions.json").read_text())
    for x in items:
        x["query"] = expand(x["q"])
    r = Retriever()
    methods = {
        "BM25": r.keyword,
        "ChromaDB": r.dense,
        "Hybrid": r.hybrid,
        "Hybrid + reranker": lambda q: [i for i, _ in r.reranked(q)],
    }
    out = {"questions": sum(bool(x["want"]) for x in items), "methods": {}, "detail": []}
    ranks = {m: [rank_of(r.chunks, f(x["query"]), x["want"]) for x in items if x["want"]] for m, f in methods.items()}
    for m, v in ranks.items():
        out["methods"][m] = {
            "hit@1": round(st.mean(x == 1 for x in v), 3),
            "hit@6": round(st.mean(bool(x) and x <= 6 for x in v), 3),
            "mrr": round(st.mean(1 / x if x else 0 for x in v), 3),
        }
        print(f"{m:18} {out['methods'][m]}")
    for x in items:
        top = r.reranked(x["query"])[0]
        out["detail"].append({"q": x["q"], "answerable": bool(x["want"]), "top": r.chunks[top[0]]["heading"], "score": round(top[1], 2)})
        print(f"{top[1]:7.2f} {'ok ' if rank_of(r.chunks, [top[0]], x['want']) else '-- '} {x['q'][:60]:60} {out['detail'][-1]['top'][:70]}")
    (ROOT / "eval" / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
