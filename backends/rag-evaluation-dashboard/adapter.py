"""RAG evaluation dashboard: compares five ways to search, from saved test results."""
from ragdash.metrics import METRICS
from ragdash.report import Report
from ragdash.strategies import NAMES

report = Report()


def run(inputs, ctx):
    metric, k = inputs.get("metric") or "complete", int(inputs.get("k") or 5)
    picked = inputs.get("documents") or "all"
    sets = None if picked == "all" else [picked]
    order = report.ranking(metric, k, sets)
    (best, top), (second, _) = order[:2]
    _, low, _ = report.lead(best, second, metric, k, sets)

    def show(value):
        return f"{value:.2f}" if metric == "mrr" else f"{value:.0%}"

    count = sum(len(report.sets[s]["questions"]) for s in sets or report.sets)
    verdict = f"{NAMES[best]} did best, at {show(top)}." if low > 0 else f"{NAMES[best]} and {NAMES[second]} are too close to separate."
    blocks = [{"type": "answer", "text": verdict, "tone": "good" if low > 0 else "warn"},
              {"type": "bars", "title": f"{METRICS[metric]}, top {k}, {count} questions", "unit": "" if metric == "mrr" else "%",
               "items": [{"label": NAMES[n], "value": round(v, 2) if metric == "mrr" else round(v * 100)} for n, v in order]}]
    if not sets:
        blocks.append({"type": "table", "title": "By set of documents", "columns": ["Documents", *NAMES.values()],
                       "rows": [[s["name"], *(show(report.average(n, metric, k, [id])) for n in NAMES)] for id, s in report.sets.items()]})
    judged = report.judged(sets)
    if judged:
        grades = {n: report.verdicts(n, sets) for n in report.judged_strategies}
        blocks.append({"type": "table", "title": f"Answers a small model wrote from the top five results, {len(judged)} questions",
                       "columns": ["Search", "Correct", "Partly right", "Wrong", "Said it could not find it"],
                       "rows": [[NAMES[n], *map(str, g.values())] for n, g in grades.items()]})
    return [*blocks, {"type": "note", "text": "The full dashboard, with every question and its passages, is the Streamlit app in projects/rag-evaluation-dashboard."}]
