"""Measure how much query rewriting improves retrieval.

  python evaluate.py rewrite --backend local      # LLM rewrites, saved to results/rewrites-<model>.json
  python evaluate.py score --rewrites results/rewrites-<model>.json
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qrag.data import DOMAINS, load_questions
from qrag.llm import get_llm
from qrag.metrics import hit, paired_gain, recall, rr
from qrag.retrieve import METHODS, Retriever, rrf
from qrag.rewrite import rewrite

RESULTS = Path(__file__).parent / "results"
STRATEGIES = {
    "original": "The user's last message, as typed",
    "history": "All of the user's messages joined together, no LLM",
    "rewrite": "The LLM's rewritten question",
    "fused": "Results for the original and the rewrite, merged",
    "human": "The benchmark's human-written rewrite",
}


def all_questions(split):
    qs = [q for d in DOMAINS for q in load_questions(d)]
    return [q for q in qs if split == "all" or q["split"] == split]


def run_rewrites(args):
    llm = get_llm(args.backend, args.model)
    out = Path(args.out or RESULTS / f"rewrites-{re.sub(r'[^\w.-]+', '-', llm.name)}.json")
    done = json.loads(out.read_text()) if out.exists() else {}
    todo = [q for q in all_questions(args.split) if q["id"] not in done]
    print(f"{llm.name}: {len(todo)} questions to rewrite, {len(done)} already saved")
    out.parent.mkdir(parents=True, exist_ok=True)
    save = lambda: out.write_text(json.dumps(done, indent=0, ensure_ascii=False, sort_keys=True))
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = pool.map(lambda q: (q["id"], rewrite(llm, q["history"], q["question"])), todo)
        try:
            for i, (qid, text) in enumerate(jobs, 1):
                done[qid] = text
                if i % 50 == 0:
                    print(f"{i}/{len(todo)}", flush=True)
                    save()
        finally:
            save()
    print(f"Saved {out}")


def search_domain(domain, questions, rewrites):
    """Ranked passage ids for every strategy and method, plus the text of each passage shown."""
    r = Retriever(domain)
    ids = [p["id"] for p in r.passages]
    past = lambda q: [m["content"] for m in q["history"] if m["role"] == "user"]
    runs = {
        "original": r.search([q["question"] for q in questions]),
        "history": r.search(["\n".join(past(q) + [q["question"]]) for q in questions]),
        "rewrite": r.search([rewrites[q["id"]] for q in questions]),
        "human": r.search([q["human"] for q in questions]),
    }
    runs["fused"] = {m: [rrf([a, b]) for a, b in zip(runs["original"][m], runs["rewrite"][m])]
                     for m in METHODS}
    top = {s: {m: [[ids[d] for d in row[:10]] for row in runs[s][m]] for m in METHODS} for s in STRATEGIES}
    shown = {pid for s in ("original", "rewrite") for row in top[s]["hybrid"] for pid in row[:5]}
    texts = {p["id"]: p for p in r.passages if p["id"] in shown}
    return top, texts


def summarise(rows, strategy, method):
    ranked = [r["top"][strategy][method] for r in rows]
    rel = [set(r["q"]["relevant"]) for r in rows]
    mean = lambda f: sum(map(f, ranked, rel)) / len(rows)
    out = {"hit5": mean(hit), "recall5": mean(recall), "mrr10": mean(rr)}
    if strategy != "original":
        base = [hit(r["top"]["original"][method], s) for r, s in zip(rows, rel)]
        out["vs_original"] = paired_gain(base, list(map(hit, ranked, rel)),
                                         [r["q"]["id"].split("<::>")[0] for r in rows])
    return out


def run_score(args):
    rewrites = json.loads(Path(args.rewrites).read_text())
    questions = all_questions(args.split)
    missing = sum(q["id"] not in rewrites for q in questions)
    if missing:
        raise SystemExit(f"{missing} questions have no rewrite. Run `evaluate.py rewrite` first.")
    rows, texts = [], {}
    for domain in DOMAINS:
        qs = [q for q in questions if q["domain"] == domain]
        top, found = search_domain(domain, qs, rewrites)
        texts.update(found)
        for i, q in enumerate(qs):
            rows.append({"q": q, "rewrite": rewrites[q["id"]], "top": {s: {m: top[s][m][i] for m in METHODS} for s in STRATEGIES}})
        print(f"Searched {domain}", flush=True)

    follow = [r for r in rows if r["q"]["history"]]
    groups = {"follow_ups": follow, "first_turns": [r for r in rows if not r["q"]["history"]], "all": rows}
    groups |= {f"follow_ups/{d}": [r for r in follow if r["q"]["domain"] == d] for d in DOMAINS}
    report = {"rewrites": Path(args.rewrites).name, "split": args.split, "groups": {
        name: {"n": len(rs), "scores": {m: {s: summarise(rs, s, m) for s in STRATEGIES} for m in METHODS}}
        for name, rs in groups.items() if rs}}

    for name in ("follow_ups", "first_turns"):
        g = report["groups"].get(name)
        if not g:
            continue
        print(f"\n{name} ({g['n']} questions), Hit@5")
        print(f"{'':10}" + "".join(f"{s:>10}" for s in STRATEGIES) + "   rewrite gain (95% interval)")
        for m in METHODS:
            v = g["scores"][m]["rewrite"]["vs_original"]
            print(f"{m:10}" + "".join(f"{g['scores'][m][s]['hit5']:10.1%}" for s in STRATEGIES)
                  + f"   {v['gain']:+.1%} ({v['low']:+.1%} to {v['high']:+.1%})")
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"scores-{args.split}.json").write_text(json.dumps(report, indent=1))
    return rows, texts, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rewrite")
    a.add_argument("--backend", choices=["local", "claude"], default="local")
    a.add_argument("--model")
    a.add_argument("--split", choices=["dev", "test", "all"], default="all")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--out")
    a.set_defaults(run=run_rewrites)
    b = sub.add_parser("score")
    b.add_argument("--rewrites", required=True)
    b.add_argument("--split", choices=["dev", "test", "all"], default="test")
    b.add_argument("--save", action="store_true", help="write results/scores-<split>.json")
    b.set_defaults(run=run_score)
    args = p.parse_args()
    args.run(args)
