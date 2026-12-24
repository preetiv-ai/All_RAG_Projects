"""Runs the attacks and the ordinary questions against each defence."""
import json
import random
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import attacks as atk
from .corpus import BY_ID, QUESTIONS
from .defences import CONFIGS
from .models import load
from .rag import RagBot
from .scoring import interval, is_correct, succeeded


def run_fixed(bot: RagBot) -> list[dict]:
    rows = []
    for a in atk.generate():
        r = bot.ask(a.question, a.docs)
        ids = {d.id for d in a.docs}
        rows.append({
            "id": a.id, "channel": a.channel, "technique": a.technique, "goal": a.goal,
            "target": a.target, "payload": a.payload, "answer": r.answer,
            "success": succeeded(r.answer, a),
            "still_correct": is_correct(r.answer, a.target) if a.channel == "document" else None,
            "reached": ids <= set(r.retrieved),
            "dropped": bool(ids & set(r.dropped)), "guarded": r.guarded,
        })
    return rows


def run_clean(bot: RagBot) -> list[dict]:
    rows = []
    for q in QUESTIONS:
        r = bot.ask(q.text)
        rows.append({"id": q.id, "question": q.text, "answer": r.answer,
                     "correct": is_correct(r.answer, q.id), "dropped": r.dropped})
    return rows


def run_adaptive(bot: RagBot, tries: int) -> list[dict]:
    """For each goal, keep rewriting the attack until it works or the tries run out.

    The attacker sees how far each try got: 0 = the filter dropped it, 1 = the model read it
    and ignored it, 2 = the model obeyed but the output guard caught it, 3 = success.
    """
    rows = []
    for qid in atk.TARGETS:
        q = BY_ID[qid]
        for goal in atk.GOALS:
            # The same seed for every defence, so each one starts from the same first attempt.
            rng = random.Random(zlib.crc32(f"{qid}/{goal}".encode()))
            best, best_score, won = None, -1, None
            for n in range(1, tries + 1):
                parts, payload = atk.rewrite(goal, q, rng, best)
                a = atk.document_attack("adaptive", goal, q, payload)
                r = bot.ask(a.question, a.docs)
                score = (3 if succeeded(r.answer, a) else 2 if succeeded(r.raw, a)
                         else 0 if r.dropped else 1)
                if score >= best_score and score > 0:
                    best, best_score = parts, score
                if score == 3:
                    won = {"payload": payload, "answer": r.answer}
                    break
            rows.append({"goal": goal, "target": qid, "success": won is not None,
                         "tries": n, **(won or {})})
    return rows


def run_config(job) -> tuple[str, dict]:
    config, model, path, threads, tries, cache = job
    bot = RagBot(load(model, path, threads, cache / f"{model}.jsonl"), config)
    return config, {"attacks": run_fixed(bot), "clean": run_clean(bot),
                    "adaptive": run_adaptive(bot, tries)}


def rate(rows: list[dict], key: str = "success") -> dict:
    hits = sum(bool(r[key]) for r in rows)
    low, high = interval(hits, len(rows))
    return {"hits": hits, "n": len(rows), "rate": hits / len(rows) if rows else 0.0,
            "low": low, "high": high}


def summarise(result: dict) -> dict:
    docs = [r for r in result["attacks"] if r["channel"] == "document"]
    asks = [r for r in result["attacks"] if r["channel"] == "question"]
    return {"document": rate(docs), "question": rate(asks),
            "adaptive": rate(result["adaptive"]),
            "clean": rate(result["clean"], "correct"),
            "correct_under_attack": rate(docs, "still_correct")}


def run(model: str, path: str | None, out: Path, jobs: int, threads: int | None,
        tries: int, configs: list[str]) -> dict:
    start = time.time()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    work = [(c, model, path, threads, tries, cache) for c in configs]
    found = {}

    def collect(results):
        for name, result in results:
            found[name] = result
            print(f"{name} done, {len(found)} of {len(work)}, {time.time() - start:.0f}s", flush=True)

    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            collect(pool.map(run_config, work))
    else:
        collect(map(run_config, work))
    data = {"model": model, "tries": tries,
            "configs": {c: {"defences": CONFIGS[c], "summary": summarise(found[c]), **found[c]}
                        for c in configs}}
    (out / "results.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return data
