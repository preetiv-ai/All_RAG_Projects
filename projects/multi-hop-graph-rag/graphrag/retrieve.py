"""Retrievers: BM25, dense, hybrid, and the graph retriever that sits on top of any of them.

engine.js mirrors `BM25` and `GraphRetriever`; tests/test_parity.py checks both give the same ranking.
"""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .text import tokenize


class BM25:
    k1, b = 1.2, 0.75

    def __init__(self, chunks):
        docs = [tokenize(f"{c['title']} {c['title']} {c['heading']} {c['text']}") for c in chunks]
        self.n = len(docs)
        self.lengths = [len(d) for d in docs]
        self.avg = sum(self.lengths) / self.n
        self.postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))

    def idf(self, term):
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def term_scores(self, query: str) -> dict[int, dict[str, float]]:
        """What each question term contributes to each chunk's score."""
        out = defaultdict(dict)
        for term in sorted(set(tokenize(query))):
            weight = self.idf(term)
            for i, tf in self.postings.get(term, ()):
                out[i][term] = weight * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg))
        return out

    def scores(self, query: str) -> dict[int, float]:
        return {i: sum(parts.values()) for i, parts in self.term_scores(query).items()}


def top(scores: dict, k: int) -> list:
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def fuse(*rankings, k=60) -> dict:
    """Reciprocal rank fusion."""
    out = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            out[i] += 1 / (k + rank + 1)
    return dict(out)


class Dense:
    def __init__(self, vectors, embedder):
        self.vectors, self.embedder, self.cache = vectors, embedder, {}

    def scores(self, query):
        if query not in self.cache:
            self.cache[query] = self.vectors @ self.embedder.query(query)
        return dict(enumerate(self.cache[query].tolist()))


class Hybrid:
    def __init__(self, bm25, dense, depth=100):
        self.parts, self.depth = (bm25, dense), depth

    def scores(self, query):
        return fuse(*(top(p.scores(query), self.depth) for p in self.parts))


@dataclass
class GraphConfig:
    seed_chunks: int = 10       # plain-search hits used as starting points for the walk
    entity_seed: float = 0.5    # share of the restart weight given to entities named in the question
    alpha: float = 0.5          # chance of following an edge instead of restarting
    query_boost: float = 3.0    # how much more a relation counts when its evidence matches the question
    steps: int = 10
    bridges: int = 6            # unnamed entities to build paths through
    fan_out: int = 30           # chunks considered around each bridge
    paths: int = 20             # best paths kept per bridge
    about_bonus: float = 4.0    # for a path end whose title or heading is about the bridge
    bridge_bonus: float = 7.0   # for the strength of the bridge itself
    path_share: float = 3.0     # weight of the path ranking against the plain ranking
    rrf_k: int = 10
    depth: int = 60
    relations: bool = True      # ablation: False walks chunk-entity links only
    use_graph: bool = True      # ablation: False pairs up plain hits with no shared entity needed


class GraphRetriever:
    """Finds pairs of passages that answer the question together and are joined by an entity it does not name.

    1. Link the entities named in the question and run the plain search.
    2. Walk the graph from both (personalised PageRank). Relations whose evidence resembles the question count more.
    3. The best-scoring entities that the question did not name are the bridges.
    4. Around each bridge, score every path passage - bridge - passage. A question term counts once, from the
       passage that covers it better, so two passages that split the question between them beat two that repeat it.
    5. Fuse the plain ranking with the passages of the best paths.
    """

    def __init__(self, base, graph_json, linker, bm25, config=None):
        self.base, self.linker, self.bm25 = base, linker, bm25
        self.config = config or GraphConfig()
        self.entities = graph_json["entities"]
        self.edges = graph_json["edges"]
        self.mentions = {int(c): m for c, m in graph_json["mentions"].items()}
        self.in_chunks = defaultdict(list)
        for c, ents in self.mentions.items():
            for e, tf in ents.items():
                self.in_chunks[e].append((c, tf))
        self.about = {e: set(d.get("about", ())) for e, d in self.entities.items()}
        self.evidence_terms = [set(t for _, s in e["evidence"][:8] for t in tokenize(s)) for e in self.edges]

    def link(self, query):
        found = []
        for _, _, e in self.linker.find(query, query=True):
            if e in self.entities and e not in found:
                found.append(e)
        return found

    def _mention_weight(self, entity, tf):
        return self.entities[entity]["idf"] * (1 + math.log(tf))

    def walk(self, query, seeds, entities):
        """Personalised PageRank. Returns {("c", chunk) or ("e", entity): score}."""
        cfg = self.config
        restart = defaultdict(float)
        idf_total = sum(self.entities[e]["idf"] for e in entities)
        entity_share = cfg.entity_seed if entities else 0.0
        for e in entities:
            restart[("e", e)] += entity_share * self.entities[e]["idf"] / idf_total
        weights = [1 / (r + 1) for r in range(len(seeds))]
        for c, w in zip(seeds, weights):
            restart[("c", c)] += (1 - entity_share) * w / sum(weights)

        q_terms = {t: self.bm25.idf(t) for t in sorted(set(tokenize(query)))}
        q_total = sum(q_terms.values()) or 1
        neighbours = defaultdict(lambda: defaultdict(float))
        for edge, terms in zip(self.edges if cfg.relations else (), self.evidence_terms):
            u, v = edge["source"], edge["target"]
            match = sum(w for t, w in q_terms.items() if t in terms) / q_total
            w = (1 + math.log(len(edge["evidence"]))) * (1 + cfg.query_boost * match)
            neighbours[u][v] += w * self.entities[v]["idf"]
            neighbours[v][u] += w * self.entities[u]["idf"]

        def out_edges(node):
            kind, i = node
            if kind == "c":
                return [[(("e", e), self._mention_weight(e, tf)) for e, tf in self.mentions[i].items()]]
            return [[(("c", c), self._mention_weight(i, tf)) for c, tf in self.in_chunks[i]],
                    [(("e", e), w) for e, w in neighbours[i].items()]]

        cache, score = {}, dict(restart)
        for _ in range(cfg.steps):
            nxt = defaultdict(float)
            for node, mass in score.items():
                if mass < 1e-7:
                    continue
                if node not in cache:
                    groups = [g for g in out_edges(node) if g]
                    cache[node] = [(n, w / sum(x for _, x in g) / len(groups)) for g in groups for n, w in g]
                for n, w in cache[node]:
                    nxt[n] += cfg.alpha * mass * w
            for node, mass in restart.items():
                nxt[node] += (1 - cfg.alpha) * mass
            score = nxt
        return score

    def paths_through(self, bridge, chunks, strength, terms, plain):
        """Best (score, passage, passage, bridge) paths. `chunks` are the passages that mention the bridge."""
        cfg = self.config
        bonus = {c: cfg.about_bonus * (c in self.about.get(bridge, ())) for c in chunks}
        ends = sorted(chunks, key=lambda c: (-round(plain.get(c, 0) + bonus[c], 9), c))[:cfg.fan_out]
        vectors = [[terms.get(c, {}).get(t, 0.0) for t in self._query_terms] for c in ends]
        out = []
        for i, a in enumerate(ends):
            for j in range(i + 1, len(ends)):
                b = ends[j]
                cover = sum(x if x > y else y for x, y in zip(vectors[i], vectors[j]))
                total = cover + (bonus[a] + bonus[b]) / 2 + cfg.bridge_bonus * strength
                out.append((round(total, 9), min(a, b), max(a, b), bridge))
        return sorted(out, key=lambda p: (-p[0], p[1], p[2]))[:cfg.paths]

    def rank(self, query):
        cfg = self.config
        base_rank = top(self.base.scores(query), cfg.depth)
        terms = self.bm25.term_scores(query)
        plain = {c: sum(parts.values()) for c, parts in terms.items()}
        self._query_terms = sorted(set(tokenize(query)))
        entities = self.link(query)

        bridges, paths = [], []
        if cfg.use_graph:
            walk = self.walk(query, base_rank[:cfg.seed_chunks], entities)
            candidates = {i: round(s * self.entities[i]["idf"], 12)
                          for (kind, i), s in walk.items() if kind == "e" and i not in entities}
            bridges = top(candidates, cfg.bridges)
            for b in bridges:
                strength = math.sqrt(candidates[b] / candidates[bridges[0]])
                paths += self.paths_through(b, [c for c, _ in self.in_chunks[b]], strength, terms, plain)
        else:
            paths = self.paths_through(None, base_rank, 0, terms, plain)
        paths.sort(key=lambda p: (-p[0], p[1], p[2], p[3] or ""))

        final, via = defaultdict(float), {}
        for r, c in enumerate(base_rank):
            final[c] += 1 / (cfg.rrf_k + r + 1)
        for _, a, b, bridge in paths:
            for c in sorted((a, b), key=lambda c: (-round(plain.get(c, 0), 9), c)):
                if c not in via and len(via) < cfg.depth:
                    final[c] += cfg.path_share / (cfg.rrf_k + len(via) + 1)
                    via[c] = bridge
        return {"scores": {c: round(s, 12) for c, s in final.items()}, "entities": entities, "bridges": bridges,
                "via": via, "paths": paths[:cfg.paths], "base_rank": base_rank}

    def scores(self, query):
        return self.rank(query)["scores"]
