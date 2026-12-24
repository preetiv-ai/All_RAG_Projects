"""Merge result files, print a summary table, and write the data the results page loads.

    python -m benchmark.report results/Qwen3.5-2B-Q4_K_M.json
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from .document import DATA
from .grading import outcome
from .run import RESULTS

KINDS = ["lookup", "multi", "scenario", "unanswerable"]


def summarise(rows: list[dict], questions: dict[str, dict]) -> dict:
    kinds = {k: [r for r in rows if questions[r["id"]]["kind"] == k] for k in KINDS}
    hits = [r["hit"] for r in rows if r.get("hit") is not None]
    cited = [bool(set(r["cited"]) & set(questions[r["id"]]["sections"]))
             for r in rows if questions[r["id"]]["sections"]]
    return {
        "n": len(rows),
        **{o: sum(r["outcome"] == o for r in rows) for o in ("correct", "wrong", "missed")},
        "by_kind": {k: {"n": len(v), "correct": sum(r["outcome"] == "correct" for r in v)}
                    for k, v in kinds.items()},
        "hit_rate": round(sum(hits) / len(hits), 3) if hits else None,
        "cites_gold_section": round(sum(cited) / len(cited), 3) if cited else None,
        "context_tokens": round(statistics.mean(r["context_tokens"] for r in rows)),
        "question_tokens": round(statistics.mean(r["question_tokens"] for r in rows)),
        "output_tokens": round(statistics.mean(r["output_tokens"] for r in rows)),
        "first_answer_seconds": round(rows[0]["context_seconds"] + rows[0]["answer_seconds"], 1),
        "typical_answer_seconds": round(statistics.median(
            r["context_seconds"] + r["answer_seconds"] for r in rows), 1),
    }


def main() -> None:
    run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    questions = {q["id"]: q
                 for q in json.loads((DATA / "questions.json").read_text(encoding="utf-8"))}
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in run["rows"]:
        # Grade again, so a corrected grading rule applies without running the model again.
        row["outcome"] = outcome(questions[row["id"]], row["answer"], row["finished"])
        groups.setdefault((row["corpus"], row["method"]), []).append(row)
    summary = {f"{c}/{m}": summarise(rows, questions) for (c, m), rows in groups.items()}

    print(f"{'condition':14} {'correct':>8} {'wrong':>6} {'missed':>7} {'tokens read':>12} "
          f"{'first':>8} {'typical':>8}")
    for name, s in summary.items():
        print(f"{name:14} {s['correct']:>4}/{s['n']:<3} {s['wrong']:>6} {s['missed']:>7} "
              f"{s['context_tokens'] + s['question_tokens']:>12,} {s['first_answer_seconds']:>7}s "
              f"{s['typical_answer_seconds']:>7}s")

    fields = ("id", "kind", "question", "answer", "sections", "evidence")
    payload = {"meta": run["meta"], "summary": summary, "rows": run["rows"],
               "questions": [{k: q[k] for k in fields} for q in questions.values()]}
    target = RESULTS / "page-data.js"
    target.write_text("window.BENCH = " + json.dumps(payload, ensure_ascii=False) + ";\n",
                      encoding="utf-8")
    print("wrote", target)


if __name__ == "__main__":
    main()
