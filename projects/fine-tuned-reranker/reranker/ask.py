"""Ask your own question and compare the three rankings.

Run: python -m reranker.ask "Should I pay off my mortgage or invest?"
"""
import argparse

from .data import ROOT, bm25_search, load
from .scoring import OFF_THE_SHELF, load_model, score_pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--show", type=int, default=3)
    args = ap.parse_args()
    corpus = load("corpus")
    cands = bm25_search(corpus, {"q": args.question}, args.depth)["q"]
    rankings = {"BM25 only": cands}
    for label, name in (("Off-the-shelf reranker", OFF_THE_SHELF), ("Fine-tuned reranker", ROOT / "model")):
        scores = score_pairs(load_model(name), [(args.question, corpus[d]) for d in cands])
        rankings[label] = [cands[i] for i in (-scores).argsort(kind="stable")]
    for label, docs in rankings.items():
        print(f"\n=== {label}")
        for i, d in enumerate(docs[:args.show], 1):
            print(f"{i}. (BM25 rank {cands.index(d) + 1}) {corpus[d][:300]}")


if __name__ == "__main__":
    main()
