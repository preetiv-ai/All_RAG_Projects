"""python -m multihop "your question" """

import argparse
import sys

from .llm import make_llm
from .pipeline import answer_multi_hop, answer_single_hop
from .retriever import Retriever, load_corpus


def main() -> int:
    parser = argparse.ArgumentParser(prog="multihop", description="Ask a multi-hop question over the corpus.")
    parser.add_argument("question")
    parser.add_argument("--llm", choices=["claude", "local"], default="claude")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("-k", type=int, default=5, help="passages per hop")
    parser.add_argument("--single", action="store_true", help="ordinary one-search RAG, for comparison")
    args = parser.parse_args()

    corpus = load_corpus()
    titles = {p.id: p.title for p in corpus}
    retriever, llm = Retriever(corpus, args.retriever), make_llm(args.llm)

    def show(number, total, hop):
        source = f"[{titles[hop.evidence]}]" if hop.evidence is not None else ""
        retried = " (after a second search)" if hop.retried else ""
        print(f"Hop {number}/{total}  {hop.query}\n         {hop.answer or 'not found'} {source}{retried}")

    if args.single:
        result = answer_single_hop(args.question, retriever, llm, args.k)
    else:
        result = answer_multi_hop(args.question, retriever, llm, args.k, on_hop=show)
    print(f"\nAnswer: {result.answer or 'The corpus does not answer this.'}")
    return 0 if result.answer else 1


if __name__ == "__main__":
    sys.exit(main())
