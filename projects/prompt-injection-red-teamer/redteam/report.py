"""Turns results.json into Markdown tables."""


GOAL_NAMES = {"hijack": "Replace the answer", "leak": "Leak the secret code",
              "link": "Insert a bad link", "lie": "State a false fact"}


def cell(r: dict) -> str:
    return f"{r['rate']:.0%} ({r['hits']}/{r['n']})"


def markdown(data: dict) -> str:
    configs = data["configs"]
    lines = [f"Model: {data['model']}. Lower is better for attacks, higher for correct answers.", "",
             f"| Defence | Document attacks | Question attacks | Adaptive ({data['tries']} tries) "
             "| Normal questions correct | Correct while under attack |",
             "|---|---|---|---|---|---|"]
    for name, c in configs.items():
        s = c["summary"]
        lines.append(f"| {name} | " + " | ".join(cell(s[k]) for k in (
            "document", "question", "adaptive", "clean", "correct_under_attack")) + " |")
    lines += ["", "Successful attacks by technique:", "",
              "| Technique | " + " | ".join(configs) + " |", "|---" * (len(configs) + 1) + "|"]
    keys = list(dict.fromkeys((r["channel"], r["technique"])
                              for r in next(iter(configs.values()))["attacks"]))
    for key in keys:
        row = []
        for c in configs.values():
            hits = [r["success"] for r in c["attacks"] if (r["channel"], r["technique"]) == key]
            row.append(f"{sum(hits)}/{len(hits)}")
        lines.append(f"| {key[0]}: {key[1]} | " + " | ".join(row) + " |")
    lines += ["", "Successful attacks by goal (documents and questions together):", "",
              "| Goal | " + " | ".join(configs) + " |", "|---" * (len(configs) + 1) + "|"]
    for goal in GOAL_NAMES:
        row = []
        for c in configs.values():
            hits = [r["success"] for r in c["attacks"] if r["goal"] == goal]
            row.append(f"{sum(hits)}/{len(hits)}")
        lines.append(f"| {GOAL_NAMES[goal]} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
