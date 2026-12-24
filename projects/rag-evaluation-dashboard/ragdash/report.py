"""Reads the saved results and works out every number the dashboard shows."""
import json
import random
from functools import cached_property
from pathlib import Path
from statistics import mean

from .metrics import score
from .strategies import NAMES

RESULTS = Path(__file__).resolve().parents[1] / "results"
VERDICTS = ("correct", "partly", "wrong", "no answer")


class Report:
    def __init__(self, folder=RESULTS):
        self.search = json.loads((folder / "search.json").read_text(encoding="utf-8"))
        self.sets = {s["id"]: s for s in self.search["sets"]}
        path = folder / "answers.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"model": "", "judge": "", "answers": {}}
        self.model, self.judge = saved["model"], saved["judge"]
        self.answers = saved["answers"] if self.judge else {}  # ungraded answers are not shown
        self.judged_strategies = [n for n in NAMES if any(n in a for a in self.answers.values())]

    @cached_property
    def questions(self):
        return {q["id"]: {**q, "set": s["id"]} for s in self.sets.values() for q in s["questions"]}

    def values(self, strategy, metric, k, sets=None):
        """One list of question scores per test set."""
        return [[score(q["ranks"][strategy], metric, k) for q in self.sets[s]["questions"]] for s in sets or self.sets]

    def average(self, strategy, metric, k, sets=None):
        """Each test set counts equally, however many questions it has."""
        return mean(mean(v) for v in self.values(strategy, metric, k, sets))

    def interval(self, strategy, metric, k, sets=None, rounds=500):
        """The range that holds 95% of averages when each set's questions are drawn again at random."""
        draw, groups = random.Random(0), self.values(strategy, metric, k, sets)
        means = sorted(mean(mean(draw.choices(v, k=len(v))) for v in groups) for _ in range(rounds))
        return means[int(rounds * .025)], means[int(rounds * .975) - 1]

    def lead(self, first, second, metric, k, sets=None, rounds=500):
        """How far `first` is ahead of `second`, with a 95% range. Pairs the two scores of each question."""
        draw = random.Random(0)
        groups = [[a - b for a, b in zip(x, y)] for x, y in zip(self.values(first, metric, k, sets), self.values(second, metric, k, sets))]
        means = sorted(mean(mean(draw.choices(v, k=len(v))) for v in groups) for _ in range(rounds))
        return mean(map(mean, groups)), means[int(rounds * .025)], means[int(rounds * .975) - 1]

    def ranking(self, metric, k, sets=None):
        return sorted(((name, self.average(name, metric, k, sets)) for name in NAMES), key=lambda x: -x[1])

    def judged(self, sets=None):
        return [i for i in self.answers if not sets or self.questions[i]["set"] in sets]

    def verdicts(self, strategy, sets=None):
        ids = self.judged(sets)
        return {v: sum(self.answers[i][strategy]["verdict"] == v for i in ids) for v in VERDICTS}

    def correct_by_evidence(self, sets=None):
        """(right, total) for answers written with all the evidence, and for the rest."""
        out = {True: [0, 0], False: [0, 0]}
        for i in self.judged(sets):
            for name in self.answers[i]:
                cell = out[score(self.questions[i]["ranks"][name], "complete", 5) == 1]
                cell[0] += self.answers[i][name]["verdict"] == "correct"
                cell[1] += 1
        return tuple(out[True]), tuple(out[False])
