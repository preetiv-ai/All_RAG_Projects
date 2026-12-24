"""Runs every strategy on every question: python -m ragdash.search_run

Writes results/search.json. Needs requirements-run.txt. Downloads two small models the first time.
"""
import json
import time
from pathlib import Path
from statistics import median

from .metrics import need_ranks
from .strategies import DEPTH, EMBEDDER, NAMES, POOL, RERANKER, Models, Searcher
from .testsets import load_all

OUT = Path(__file__).resolve().parents[1] / "results" / "search.json"
SHOWN = 5  # passages kept per question for the dashboard


def main():
    models, sets = Models(), []
    for s in load_all():
        start = time.time()
        searcher = Searcher(s.passages, models)
        built, times, used, questions = time.time() - start, {m: [] for m in NAMES}, set(), []
        for q in s.questions:
            row = {**q, "ranks": {}, "top": {}}
            for name in NAMES:
                start = time.perf_counter()
                ranking = getattr(searcher, name)(q["question"])[:DEPTH]
                times[name].append((time.perf_counter() - start) * 1000)
                row["ranks"][name] = need_ranks(ranking, q["gold"])
                row["top"][name] = ranking[:SHOWN]
                used.update(row["top"][name])
            row["gold"] = [need[:3] for need in q["gold"]]
            used.update(i for need in row["gold"] for i in need)
            questions.append(row)
        sets.append({"id": s.id, "name": s.name, "about": s.about, "size": len(s.passages), "questions": questions,
                     "ms": {m: round(median(t), 1) for m, t in times.items()},
                     "passages": {str(i): {"title": s.passages[i]["title"], "text": s.passages[i]["text"][:1200]} for i in sorted(used)}})
        print(f"{s.name}: {len(questions)} questions, {len(s.passages)} passages, indexed in {built:.0f}s, ms per question {sets[-1]['ms']}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"embedder": EMBEDDER, "reranker": RERANKER, "pool": POOL, "depth": DEPTH, "sets": sets}, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
