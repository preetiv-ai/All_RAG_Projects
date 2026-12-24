"""Build the knowledge graph (networkx) and save it for the CLI, the evaluation and the browser demo.

    python -m graphrag.graph            rule-based extraction, no API key
    python -m graphrag.graph --claude   also merges triples from data/llm_triples.json (see llm_extract.py)
"""
import json
import math
import sys
from collections import Counter, defaultdict

import networkx as nx

from .entities import DATA, Linker, build_entities, load_corpus
from .extract import extract


def build(chunks, glossary, extra_triples=()):
    entities = build_entities(chunks, glossary)
    linker = Linker(entities)
    n = len(chunks)

    mentions = {}  # chunk id -> {entity: weight}
    about = defaultdict(list)  # entity -> chunks titled or headed with it
    for chunk in chunks:
        counts = Counter(e for _, _, e in linker.find(chunk["text"]))
        heading = {e for _, _, e in linker.find(f"{chunk['title']}. {chunk['heading'].replace(' > ', '. ')}")}
        for e in heading:
            counts[e] += 2
            about[e].append(chunk["id"])
        mentions[chunk["id"]] = dict(counts)
    df = Counter(e for m in mentions.values() for e in m)

    graph = nx.MultiDiGraph()
    for eid, ent in entities.items():
        if df[eid]:
            graph.add_node(eid, name=ent["name"], type=ent["type"], aliases=ent["aliases"],
                           df=df[eid], about=about[eid], idf=round(math.log(1 + n / df[eid]), 4))
    grouped = defaultdict(list)
    for t in [*extract(chunks, linker), *extra_triples]:
        if t["source"] in graph and t["target"] in graph and t["source"] != t["target"]:
            grouped[(t["source"], t["relation"], t["target"])].append((t["chunk"], t["evidence"]))
    for (src, rel, dst), evidence in grouped.items():
        graph.add_edge(src, dst, key=rel, relation=rel, evidence=evidence)

    return graph, mentions, linker


def to_json(graph, mentions):
    return {
        "entities": {n: d for n, d in graph.nodes(data=True)},
        "edges": [{"source": u, "relation": d["relation"], "target": v, "evidence": d["evidence"]}
                  for u, v, d in graph.edges(data=True)],
        "mentions": {str(c): m for c, m in mentions.items()},
    }


def main():
    corpus, glossary = load_corpus()
    extra = []
    if "--claude" in sys.argv:
        extra = json.loads((DATA / "llm_triples.json").read_text(encoding="utf-8"))
    graph, mentions, _ = build(corpus["chunks"], glossary, extra)
    (DATA / "graph.json").write_text(json.dumps(to_json(graph, mentions), ensure_ascii=False), encoding="utf-8")
    print(f"{graph.number_of_nodes()} entities, {graph.number_of_edges()} typed relations")


if __name__ == "__main__":
    main()
