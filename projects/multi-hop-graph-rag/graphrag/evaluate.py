"""Compare plain and graph retrieval on eval/questions.json.

    python -m graphrag.evaluate            BM25, dense, hybrid, each with and without the graph
    python -m graphrag.evaluate --no-dense BM25 only, no model download

A hop counts as found when a retrieved chunk contains its evidence. `both hops @k` is the share of questions
for which every hop was found in the top k.
"""
import json
import re
import sys
from pathlib import Path

from .entities import DATA, Linker, load_corpus
from .retrieve import BM25, Dense, GraphConfig, GraphRetriever, Hybrid, top

ROOT = Path(__file__).resolve().parent.parent


def load_questions(chunks):
    questions = json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))
    for q in questions:
        q["gold"] = [{c["id"] for c in chunks if re.search(h["evidence"], c["text"], re.S)} for h in q["hops"]]
        if not all(q["gold"]):
            raise ValueError(f"{q['id']} has evidence that matches nothing in the corpus")
    return questions


def measure(retriever, questions, ks=(5, 10)):
    rows = []
    for q in questions:
        ranked = top(retriever.scores(q["question"]), max(ks))
        rows.append({"id": q["id"], "found": {k: [bool(g & set(ranked[:k])) for g in q["gold"]] for k in ks}})
    return rows


def summarise(rows, k):
    n = len(rows)
    return {"all_hops": sum(all(r["found"][k]) for r in rows) / n,
            "hop_recall": sum(sum(r["found"][k]) / len(r["found"][k]) for r in rows) / n, "n": n}


def load_all(dense=True):
    corpus, _ = load_corpus()
    chunks = corpus["chunks"]
    graph = json.loads((DATA / "graph.json").read_text(encoding="utf-8"))
    linker = Linker(graph["entities"])
    bm25 = BM25(chunks)
    bases = {"BM25": bm25}
    if dense:
        from .embed import Embedder, corpus_vectors
        embedder = Embedder()
        bases["Dense"] = Dense(corpus_vectors(chunks, DATA, embedder), embedder)
        bases["Hybrid"] = Hybrid(bm25, bases["Dense"])
    return chunks, graph, linker, bm25, bases


def main():
    chunks, graph, linker, bm25, bases = load_all("--no-dense" not in sys.argv)
    questions = load_questions(chunks)
    results = {}
    print(f"{'':18}{'':8}{'both hops':>20}{'single-hop':>20}")
    print(f"{'retriever':18}{'split':8}{'@5':>10}{'@10':>10}{'@5':>10}{'@10':>10}")
    for name, base in bases.items():
        variants = [(name, base), (f"{name} + graph", GraphRetriever(base, graph, linker, bm25))]
        if name == "BM25":
            for note, config in (("no relations", GraphConfig(relations=False)), ("no graph", GraphConfig(use_graph=False))):
                variants.append((f"  {note}", GraphRetriever(base, graph, linker, bm25, config)))
        for label, retriever in variants:
            rows = {r["id"]: r for r in measure(retriever, questions)}
            results[label.strip()] = {"per_question": list(rows.values())}
            for split in ("dev", "test"):
                cells = []
                for typ in ("multi", "single"):
                    part = [rows[q["id"]] for q in questions if q["split"] == split and q["type"] == typ]
                    for k in (5, 10):
                        s = summarise(part, k)
                        results[label.strip()][f"{split}_{typ}@{k}"] = s
                        cells.append(f"{s['all_hops']:.0%}")
                print(f"{label:18}{split:8}" + "".join(f"{c:>10}" for c in cells))
    if "--no-dense" not in sys.argv:
        (ROOT / "eval/results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
