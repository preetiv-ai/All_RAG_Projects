"""Turn saved test scores into results/results.json, results/results.md and the demo page data.

Run: python -m reranker.report
"""
import json
import random

from .data import DATA, ROOT, load
from .metrics import paired_bootstrap, score_all

BASE, V1, V2 = "off-the-shelf", "v1", "v2"
NAMES = {"bm25": "BM25 only", BASE: "Off-the-shelf reranker", V1: "Fine-tuned v1 (all accepted answers)",
         V2: "Fine-tuned v2 (retrieved answers only)"}
METRICS = ["ndcg@10", "mrr@10", "hit@1", "hit@5"]
DEMO_QUESTIONS, DEMO_TOP, DEMO_CHARS = 100, 5, 420


def rank(scores, depth=None, candidates=None):
    """Order by score. With depth, only the first `depth` BM25 candidates take part."""
    keep = scores if depth is None else candidates[:depth]
    return sorted(keep, key=lambda d: -scores[d])


def summarise(rankings, relevant):
    return {m: round(float(v.mean()), 4) for m, v in score_all(rankings, relevant).items()}


def main():
    test, corpus = load("test"), load("corpus")
    relevant = {q: set(r["relevant"]) for q, r in test.items()}
    raw = {n: load(f"scores-{n}") for n in (BASE, V1, V2)}
    rankings = {"bm25": {q: r["candidates"] for q, r in test.items()}}
    for n, r in raw.items():
        rankings[n] = {q: rank(r["scores"][q]) for q in test}
    per_q = {n: score_all(r, relevant) for n, r in rankings.items()}

    # The best any reranker could do: every relevant answer BM25 found, placed first.
    ceiling = {q: sorted(r["candidates"], key=lambda d: d not in relevant[q]) for q, r in test.items()}
    diffs = {n: per_q[n]["ndcg@10"] - per_q[BASE]["ndcg@10"] for n in (V1, V2)}
    out = {
        "questions": len(test),
        "depth": raw[BASE]["depth"],
        "max_length": raw[BASE]["max_length"],
        "systems": {n: {m: round(float(per_q[n][m].mean()), 4) for m in METRICS} for n in NAMES},
        "ceiling": summarise(ceiling, relevant),
        "minus_off_the_shelf": {
            n: {m: paired_bootstrap(per_q[BASE][m], per_q[n][m]) for m in METRICS} for n in ("bm25", V1, V2)},
        "v2_minus_v1": {m: paired_bootstrap(per_q[V1][m], per_q[V2][m]) for m in METRICS},
        "per_question_ndcg": {n: {"better": int((d > 1e-9).sum()), "same": int((abs(d) <= 1e-9).sum()),
                                  "worse": int((d < -1e-9).sum())} for n, d in diffs.items()},
        "seconds_per_question": {n: round(r["seconds_per_question"], 2) for n, r in raw.items()},
    }

    # The same scores, as if BM25 had passed on fewer candidates.
    out["by_depth"] = {}
    for k in (20, 50, 100):
        at_k = {n: score_all({q: rank(r["scores"][q], k, test[q]["candidates"]) for q in test}, relevant)["ndcg@10"]
                for n, r in raw.items()}
        out["by_depth"][k] = {**{n: round(float(v.mean()), 4) for n, v in at_k.items()},
                              "minus_off_the_shelf": {n: paired_bootstrap(at_k[BASE], at_k[n]) for n in (V1, V2)}}

    # Where each reranker's top 5 came from, and how often those picks were right.
    out["top5_from_bm25_rank"] = {}
    for n in raw:
        picks = [(test[q]["candidates"].index(d) + 1, d in relevant[q]) for q in test for d in rankings[n][q][:5]]
        out["top5_from_bm25_rank"][n] = {
            label: {"share": round(sum(lo <= p <= hi for p, _ in picks) / len(picks), 3),
                    "accepted": round(sum(ok for p, ok in picks if lo <= p <= hi) / max(1, sum(lo <= p <= hi for p, _ in picks)), 3)}
            for label, lo, hi in (("1-20", 1, 20), ("21-50", 21, 50), ("51-100", 51, 100))}

    if (DATA / "scores-off-the-shelf-512.json").exists():
        long = load("scores-off-the-shelf-512")
        qs, depth = list(long["scores"]), long["depth"]
        rows = {"off-the-shelf, 512 tokens": {q: rank(long["scores"][q]) for q in qs}}
        for n, r in raw.items():
            rows[f"{n}, {r['max_length']} tokens"] = {
                q: rank(r["scores"][q], depth, test[q]["candidates"]) for q in qs}
        out["input_length_check"] = {"questions": len(qs), "depth": depth,
                                     "systems": {n: summarise(r, relevant) for n, r in rows.items()}}

    (ROOT / "results" / "results.json").write_text(json.dumps(out, indent=1))
    lines = ["| System | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for n, label in NAMES.items():
        lines.append(f"| {label} | " + " | ".join(f"{out['systems'][n][m]:.3f}" for m in METRICS) + " |")
    lines.append("| Best possible with these candidates | " + " | ".join(f"{out['ceiling'][m]:.3f}" for m in METRICS) + " |")
    (ROOT / "results" / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: v for k, v in out.items() if k not in ("systems", "ceiling")}, indent=1))

    # Demo: a seeded random sample of test questions, so wins and losses show at their true rate.
    order = {q: i for i, q in enumerate(test)}
    sample = random.Random(0).sample(list(test), min(DEMO_QUESTIONS, len(test)))
    texts, items = {}, []
    for q in sample:
        lists = {}
        for n in raw:
            lists[n] = [{"id": d, "ok": d in relevant[q], "bm25": test[q]["candidates"].index(d) + 1}
                        for d in rankings[n][q][:DEMO_TOP]]
            for d in rankings[n][q][:DEMO_TOP]:
                t = corpus[d]
                texts[d] = t if len(t) <= DEMO_CHARS else t[:DEMO_CHARS].rsplit(" ", 1)[0] + " ..."
        items.append({"q": test[q]["query"], "lists": lists,
                      "ndcg": {n: round(float(per_q[n]["ndcg@10"][order[q]]), 3) for n in raw}})
    demo = {"results": out, "names": NAMES, "texts": texts, "items": items}
    (ROOT / "demo-data.js").write_text("window.DEMO = " + json.dumps(demo).replace("</", "<\\/") + ";\n")


if __name__ == "__main__":
    main()
