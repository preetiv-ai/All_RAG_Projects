"""Load FiQA and build BM25 candidate lists. Output goes to data/ (rebuildable, not committed).

Run: python -m reranker.data
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TOP_K = 100
SPLITS = {"train": "train", "dev": "validation", "test": "test"}


def load_corpus():
    from datasets import load_dataset
    rows = load_dataset("BeIR/fiqa", "corpus", split="corpus")
    # A few FiQA answers are empty; they can never be a useful result.
    return {r["_id"]: " ".join(r["text"].split()) for r in rows if r["text"].strip()}


def load_queries():
    from datasets import load_dataset
    rows = load_dataset("BeIR/fiqa", "queries", split="queries")
    return {r["_id"]: r["text"].strip() for r in rows}


def load_qrels(split):
    from datasets import load_dataset
    qrels = defaultdict(set)
    for r in load_dataset("BeIR/fiqa-qrels", split=SPLITS[split]):
        if r["score"] > 0:
            qrels[str(r["query-id"])].add(str(r["corpus-id"]))
    return dict(qrels)


def bm25_search(corpus, queries, k=TOP_K):
    """Return {query_id: [doc_id, ...]} best first."""
    import bm25s
    import Stemmer
    stemmer = Stemmer.Stemmer("english")
    doc_ids = list(corpus)
    tok = lambda texts: bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
    index = bm25s.BM25(k1=0.9, b=0.4)
    index.index(tok([corpus[d] for d in doc_ids]), show_progress=False)
    qids = list(queries)
    hits, _ = index.retrieve(tok([queries[q] for q in qids]), k=min(k, len(doc_ids)), show_progress=False)
    return {q: [doc_ids[i] for i in row] for q, row in zip(qids, hits)}


def save(name, obj):
    DATA.mkdir(exist_ok=True)
    (DATA / f"{name}.json").write_text(json.dumps(obj))


def load(name):
    path = DATA / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python -m reranker.data")
    return json.loads(path.read_text())


def main():
    corpus, queries = load_corpus(), load_queries()
    save("corpus", corpus)
    seen = {}
    for split in SPLITS:
        qrels = load_qrels(split)
        qs = {q: queries[q] for q in qrels}
        cands = bm25_search(corpus, qs)
        save(split, {q: {"query": qs[q], "relevant": sorted(qrels[q]), "candidates": cands[q]} for q in qs})
        found = sum(len(qrels[q] & set(cands[q])) / len(qrels[q]) for q in qs) / len(qs)
        seen[split] = (set(qs), {t.lower() for t in qs.values()}, set().union(*qrels.values()))
        print(f"{split}: {len(qs)} questions, {sum(map(len, qrels.values()))} relevant answers, BM25 recall@{TOP_K} {found:.3f}")
    for other in ("dev", "test"):
        for i, what in enumerate(("question ids", "question texts", "relevant answers")):
            print(f"overlap train/{other} {what}: {len(seen['train'][i] & seen[other][i])}")


if __name__ == "__main__":
    main()
