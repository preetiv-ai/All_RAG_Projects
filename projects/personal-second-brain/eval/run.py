"""Measure search and answers on eval/questions.json.

    python -m eval.run              which search finds the right passage (needs the embedding model)
    python -m eval.run --answers    also has the chat model answer every test question
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from kb import ask as ask_mod
from kb import config as config_mod
from kb.cli import main as kb
from kb.db import connect

HERE = Path(__file__).parent


def place(sources: list[dict], want: list[str]) -> int | None:
    path, section = want
    return next((s["n"] for s in sources if s["path"] == path and s["locator"].removeprefix("§ ").split(" › ")[-1] == section), None)


def search_scores(con, cfg, questions: list[dict]) -> dict:
    answerable = [q for q in questions if q["source"]]
    out = {}
    for mode in ("keyword", "meaning", "hybrid"):
        places = [place(ask_mod.retrieve(con, cfg, q["q"], mode=mode)["sources"], q["source"]) for q in answerable]
        out[mode] = {"first": sum(p == 1 for p in places), "in_top_3": sum(bool(p and p <= 3) for p in places),
                     "in_top_6": sum(bool(p) for p in places), "of": len(places)}
    return out


def answer_scores(con, cfg, questions: list[dict]) -> dict:
    rows = []
    for q in questions:
        t0, text, done, sources = time.time(), "", {}, []
        for e in ask_mod.ask(con, cfg, q["q"]):
            if e["type"] == "text":
                text += e["text"]
            elif e["type"] == "sources":
                sources = e["sources"]
            elif e["type"] == "done":
                done = e
        if q["source"]:
            right = done["answered"] and all(
                any(a.lower() in text.lower() for a in want.split("|")) for want in q["answer"])
        else:
            right = not done["answered"]
        rows.append({"q": q["q"], "right": right, "answerable": bool(q["source"]), "answer": text,
                     "cited_right": bool(q["source"]) and place(sources, q["source"]) in done["cited"],
                     "warnings": done["warnings"], "seconds": round(time.time() - t0, 1)})
        print("  ok  " if right else "  MISS", q["q"], "->", text.replace("\n", " ") or "(not found)", done["warnings"] or "", flush=True)
    yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    return {"model": cfg.chat_model, "right": sum(r["right"] for r in yes), "of": len(yes),
            "cited_right_passage": sum(r["cited_right"] for r in yes),
            "correctly_said_not_found": sum(r["right"] for r in no), "of_unanswerable": len(no), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--set", default="test", choices=["tune", "test"])
    ap.add_argument("--model", help="chat model to use instead of the configured one")
    ap.add_argument("--out", type=Path, help="save results as JSON")
    a = ap.parse_args()

    # Always measured on the sample notes, in a catalog of its own.
    conf = HERE.parent / "data" / "eval" / "config.toml"
    conf.parent.mkdir(parents=True, exist_ok=True)
    text = (HERE.parent / "config.example.toml").read_text(encoding="utf-8")
    conf.write_text(text.replace('dir = "data" ', 'dir = "data/eval" '), encoding="utf-8")
    kb(["--config", str(conf), "index"])
    cfg = config_mod.load(conf)
    if a.model:
        cfg.chat_model = a.model
    con = connect(cfg.db_path)
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))[a.set]

    result = {"set": a.set, "search": search_scores(con, cfg, questions)}
    for mode, s in result["search"].items():
        print(f"{mode:>8}: first {s['first']}/{s['of']}, top 3 {s['in_top_3']}/{s['of']}, top 6 {s['in_top_6']}/{s['of']}")
    if a.answers:
        result["answers"] = r = answer_scores(con, cfg, questions)
        print(f"{r['model']}: right {r['right']}/{r['of']}, cited the right passage {r['cited_right_passage']}/{r['of']}, "
              f"said not found {r['correctly_said_not_found']}/{r['of_unanswerable']}")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
