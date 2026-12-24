"""Measure retrieval: python eval/run.py --repo path/to/flask

Settings were chosen on the "dev" questions. The "test" questions were written
at the same time but only used to report the final numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from code_rag import index  # noqa: E402
from code_rag.embed import Embedder  # noqa: E402
from code_rag.retriever import Retriever  # noqa: E402

PREFIX = "src/flask/"
WINDOW, STEP = 40, 30  # lines, for the ordinary fixed-size baseline


def score(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r) / n,
    }


def first_rank(ids: list[str], gold: set[str]) -> int | None:
    return next((i + 1 for i, x in enumerate(ids) if x in gold), None)


def fixed_windows(repo: Path, embedder: Embedder):
    """The usual way to split text: every N lines, with some overlap."""
    windows, texts = [], []
    for path in sorted((repo / PREFIX).rglob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        rel = path.relative_to(repo).as_posix()
        for start in range(0, max(1, len(lines) - WINDOW + STEP), STEP):
            part = lines[start : start + WINDOW]
            windows.append((rel, start + 1, start + len(part)))
            texts.append(rel + "\n" + "\n".join(part))
    return windows, embedder.encode(texts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, help="Flask checkout; adds the fixed-size baseline")
    args = parser.parse_args()

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    _, chunks, vectors = index.load(HERE.parent / "index")
    embedder = Embedder()
    r = Retriever(chunks, vectors, embedder)
    report: dict = {}

    for split in ("dev", "test"):
        rows = {}
        qs = [(kind, q, {PREFIX + g for g in gold}) for kind, q, gold in questions[split]]
        for mode in ("bm25", "dense", "hybrid"):
            ranks = [
                first_rank([c.id for c, _ in r.search(q, 10, mode).hits], gold)
                for _, q, gold in qs
            ]
            rows[mode] = score(ranks)
            if mode == "hybrid":
                for kind in ("named", "described"):
                    rows[f"hybrid, {kind} only"] = score(
                        [x for x, (k, _, _) in zip(ranks, qs) if k == kind]
                    )
                rows["hybrid misses"] = [
                    q for x, (_, q, _) in zip(ranks, qs) if x is None or x > 5
                ]
        # Claude also gets the functions one call away from the best match.
        given = 0
        for _, q, gold in qs:
            found = r.search(q)
            given += bool(gold & {c.id for c in [h[0] for h in found.hits] + r.neighbours(found)})
        rows["right code among the sources given to Claude"] = f"{given}/{len(qs)}"
        kept = sum(r.search(q).answerable for _, q, _ in qs)
        off = questions[f"off_topic_{split}"]
        refused = sum(not r.search(q).answerable for q in off)
        rows["real questions answered"] = f"{kept}/{len(qs)}"
        rows["off-topic questions refused"] = f"{refused}/{len(off)}"
        report[split] = rows

    if args.repo:
        windows, wvec = fixed_windows(args.repo, embedder)
        for split in ("dev", "test"):
            found = {"fixed windows": [0, 0], "one chunk per function": [0, 0]}
            qs = questions[split]
            for _, q, gold in qs:
                targets = [r.by_id[PREFIX + g] for g in gold]
                qv = embedder.query(q)
                w = [windows[i] for i in np.argsort(-(wvec @ qv), kind="stable")[:5]]
                c = [chunks[i] for i in np.argsort(-(vectors @ qv), kind="stable")[:5]]
                spans = {
                    "fixed windows": w,
                    "one chunk per function": [(x.path, x.start, x.end) for x in c],
                }
                for name, top in spans.items():
                    touched = any(
                        p == t.path and a <= t.start <= b for t in targets for p, a, b in top
                    )
                    whole = any(
                        p == t.path and a <= t.start and b >= t.end
                        for t in targets for p, a, b in top
                    )
                    found[name][0] += touched
                    found[name][1] += whole
            report[split]["chunking, dense search only"] = {
                k: {"found start of the right code": f"{a}/{len(qs)}",
                    "found all of it in one piece": f"{b}/{len(qs)}"}
                for k, (a, b) in found.items()
            }

    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
