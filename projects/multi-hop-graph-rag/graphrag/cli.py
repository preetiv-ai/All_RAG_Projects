"""Ask a question from the terminal.

    python -m graphrag.cli "How many times are the objects a CronJob creates retried?"
    python -m graphrag.cli --plain "..."     plain BM25 search, for comparison
    python -m graphrag.cli --claude "..."    let Claude write the answer from the passages
"""
import argparse
import textwrap

from .evaluate import load_all
from .retrieve import GraphRetriever, top
from .text import sentences, tokenize


def best_sentence(question, text, bm25, extra=""):
    terms = set(tokenize(f"{question} {extra}"))
    options = sentences(text) or [text]
    return max(options, key=lambda s: sum(bm25.idf(t) for t in terms & set(tokenize(s))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--claude", action="store_true")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    chunks, graph, linker, bm25, _ = load_all(dense=False)
    via = {}
    if args.plain:
        ranked = top(bm25.scores(args.question), args.k)
    else:
        result = GraphRetriever(bm25, graph, linker, bm25).rank(args.question)
        ranked, via = top(result["scores"], args.k), result["via"]
        name = lambda e: graph["entities"][e]["name"]
        print("Named in the question:", ", ".join(map(name, result["entities"])) or "none")
        print("Bridges from the graph:", ", ".join(map(name, result["bridges"])) or "none", "\n")
    for i, c in enumerate(ranked, 1):
        chunk = chunks[c]
        note = f"  (via {graph['entities'][via[c]]['name']})" if c in via else ""
        print(f"[{i}] {chunk['title']} > {chunk['heading']}{note}\n    {chunk['url']}")
        quote = best_sentence(args.question, chunk["text"], bm25, graph["entities"][via[c]]["name"] if c in via else "")
        print(textwrap.indent(textwrap.fill(quote, 100), "    "), "\n")
    if args.claude:
        from .claude import answer
        print(answer(args.question, [chunks[c] for c in ranked]))


if __name__ == "__main__":
    main()
