"""Write data/multihop/demo.json, the data behind multihop.html:

    python -m multihop.export_web eval/multihop/test-local-hybrid.json
"""

import json
import sys
from pathlib import Path

from .pipeline import PLAN_EXAMPLES, PLAN_SCHEMA, PLAN_SYSTEM, READ_SCHEMA, READ_SYSTEM
from .retriever import DATA


def main(path: str) -> None:
    results = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in json.loads((DATA / "questions.json").read_text(encoding="utf-8"))}
    rows = [{**{k: questions[r["id"]][k] for k in ("id", "hops", "question", "answers", "gold_steps")},
             "scores": r["scores"], "runs": r["runs"]} for r in results["rows"]]
    demo = {
        "summary": {k: results[k] for k in ("config", "overall", "by_hops")},
        "prompts": {"plan": PLAN_SYSTEM, "plan_examples": PLAN_EXAMPLES, "read": READ_SYSTEM, "plan_schema": PLAN_SCHEMA, "read_schema": READ_SCHEMA},
        "rows": rows,
    }
    out = DATA / "demo.json"
    out.write_text(json.dumps(demo, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {len(rows)} questions, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1])
