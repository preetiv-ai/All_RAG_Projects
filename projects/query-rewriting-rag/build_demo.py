"""Build docs/data.js for the demo page from saved rewrites (test questions only)."""
import argparse
import json
from pathlib import Path

from evaluate import STRATEGIES, run_score
from qrag.data import DOMAINS

SNIPPET = 170


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rewrites", required=True)
    args = p.parse_args()
    args.split, args.save = "test", True
    rows, texts, report = run_score(args)

    index = {}
    def passage(pid):
        return index.setdefault(pid, len(index))

    questions = []
    for r in rows:
        q = r["q"]
        if not q["history"]:
            continue
        last = lambda role: next((m["content"] for m in reversed(q["history"]) if m["role"] == role), "")
        questions.append({
            "d": q["domain"], "t": q["turn"], "q": q["question"], "h": q["human"],
            "r": r["rewrite"], "pu": last("user")[:200], "pa": last("assistant")[:260],
            "a": [passage(i) for i in r["top"]["original"]["hybrid"][:5]],
            "b": [passage(i) for i in r["top"]["rewrite"]["hybrid"][:5]],
        })
        shown = set(questions[-1]["a"] + questions[-1]["b"])
        questions[-1]["ok"] = [index[i] for i in q["relevant"] if index.get(i) in shown]
    passages = [{"t": " ".join((texts[pid]["title"] or "").split())[:80],
                 "s": " ".join(texts[pid]["text"].split())[:SNIPPET]} for pid in index]
    data = {"report": report, "strategies": STRATEGIES, "domains": DOMAINS,
            "questions": questions, "passages": passages}
    out = Path(__file__).parent / "docs" / "data.js"
    out.write_text("window.DATA=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(questions)} questions)")


if __name__ == "__main__":
    main()
