"""Answer from the table itself: find the row, find the column, read the cell.

No model is involved, so the answer is always a value printed in the PDF (or a
difference of two), with the cell it came from. docs/engine.js mirrors this file.
"""
import re

from .index import flat
from .text import tokens

HIGH = re.compile(r"\b(highest|largest|most|biggest|greatest|maximum|top)\b", re.I)
LOW = re.compile(r"\b(lowest|smallest|least|fewest|minimum)\b", re.I)
DIFF = re.compile(r"\b(difference|how (?:many|much) (?:more|fewer|less|higher|lower)|by how (?:much|many)|"
                  r"(?:rise|fall|fell|rose|change|increase|decrease|drop)\w* (?:from|between)|"
                  r"how many percentage points)\b", re.I)
PICK = re.compile(r"^\s*(?:in |for |on |at )?(?:which|what|who)\b", re.I)
ASK_PCT = re.compile(r"\b(percent|percentage|share|proportion)\b|%", re.I)
ASK_NUM = re.compile(r"\bhow many\b|\bnumber of\b", re.I)
HEAD_PCT = re.compile(r"%|\bpercent|\bproportion|\bshare", re.I)
HEAD_NUM = re.compile(r"^(?:.* )?(?:no\.?|n ?=?|number|count|freq\.?)$", re.I)
TOTAL = re.compile(r"\b(total|all|overall|sum|average|other)\b", re.I)
GENERIC = {"number", "percent", "percentage", "share", "rate", "total", "value", "amount", "year", "people"}


def number(s):
    """'$1,314,000' -> 1314000.0, '(4.7)' -> 4.7, '12.4*' -> 12.4; None if it is not a number."""
    s = re.sub(r"[‐‑‒–—−]", "-", s)
    m = re.match(r"^[^\w\-.]*(-?)[^\w.]*(\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?|\d*\.?\d+)", s)
    return float(m.group(1) + re.sub(r"[ ,]", "", m.group(2))) if m else None


def decimals(s):
    m = re.search(r"\.(\d+)", s)
    return len(m.group(1)) if m else 0


SURE = 0.43     # below this share of the question's words, say "not found" (set on the tuning questions)


class Lookup:
    def __init__(self, tables, bm25):
        self.tables = tables
        self.idf = lambda w: bm25.idf.get(w, bm25.top) * (0.35 if w in GENERIC else 1)
        self.prep = []
        for t in tables:
            self.prep.append({
                "unit": [self.unit(t, c) for c in range(len(t["headers"]))],
                "cap": set(tokens(t["caption"])),
                "heads": [self.words(flat(h)) for h in t["headers"]],
                "rows": [self.words(r["label"]) for r in t["rows"]],
                "groups": [set(tokens(r["group"])) for r in t["rows"]],
            })

    @staticmethod
    def unit(t, c):
        """'pct', 'num' or '' for a column, from its header or its values."""
        h = flat(t["headers"][c])
        if HEAD_PCT.search(h):
            return "pct"
        if HEAD_NUM.match(h):
            return "num"
        vals = [r["values"][c - 1] for r in t["rows"] if c and r["values"][c - 1]]
        if vals and sum("%" in v or re.match(r"^\(\d+\.\d\)$", v) is not None for v in vals) > 0.5 * len(vals):
            return "pct"
        return "rate" if re.search(r"\brate\b|\bCI\b", h, re.I) else ""

    @staticmethod
    def words(s):
        w = set(tokens(s))
        for x in list(w):                       # "1995 (*)" and "2005-06" also answer to their year
            m = re.match(r"^((?:19|20)\d\d)[-/]\d{1,4}$", x)
            if m:
                w.add("~" + m.group(1))
        return w

    def match(self, q, label, partial=0.5):
        """Weight of question words found in a label, reduced when the label says more than was asked."""
        hit = sum(self.idf(w) for w in q if w in label)
        soft = sum(0.4 * self.idf(w) for w in q if w not in label and "~" + w in label)
        total = sum(self.idf(w) for w in label if w[0] != "~") or 1
        return (hit + soft) * (partial + (1 - partial) * min(1, (hit + soft) / total))

    def score_table(self, q, ti, question):
        """Best row and column of one table for this question, and how well they fit."""
        t, p = self.tables[ti], self.prep[ti]
        cols = [self.match(q, h) for h in p["heads"]]
        ask = "num" if ASK_NUM.search(question) else "pct" if ASK_PCT.search(question) else ""
        if ask and len(set(p["unit"][1:])) > 1:         # units only help when the columns differ
            for c, u in enumerate(p["unit"]):
                cols[c] += 2.5 if u == ask else -2.5 if u in ("pct", "num", "rate") else 0
        rows = []
        for i, r in enumerate(t["rows"]):
            own, group = self.match(q, p["rows"][i], 0.35), self.match(q, p["groups"][i])
            s = own + (0.9 if own else 0.5) * group
            if TOTAL.search(r["label"]) and s > 0:
                s *= 0.8
            rows.append(s)
        return cols, rows

    def covered(self, q, *sets):
        words = set().union(*sets)
        got = sum(self.idf(w) for w in q if w in words or "~" + w in words)
        return got / (sum(self.idf(w) for w in q) or 1)

    def answer(self, question, ranked, limit=8):
        """ranked: chunk hits best first, as (table index, row index)."""
        q = list(dict.fromkeys(tokens(question)))
        order = list(dict.fromkeys(t for t, _ in ranked))[:limit]
        want = "diff" if DIFF.search(question) else \
            "high" if HIGH.search(question) and PICK.match(question) else \
            "low" if LOW.search(question) and PICK.match(question) else "cell"
        if want in ("high", "low"):
            q = [w for w in q if not HIGH.search(w) and not LOW.search(w)]
        best = None
        for place, ti in enumerate(order):
            a = getattr(self, want if want in ("diff", "cell") else "extreme")(q, ti, question)
            if a is None:
                continue
            a["score"] = a["cover"] * (1 + 0.45 / (1 + place))
            if best is None or a["score"] > best["score"]:
                best = a
        if best:
            best["sure"] = best["cover"] >= SURE
        return best

    def result(self, q, ti, cells, text, kind, extra=()):
        t, p = self.tables[ti], self.prep[ti]
        sets = [p["cap"], *extra]
        for r, c in cells:
            sets += [p["rows"][r], p["groups"][r], p["heads"][c + 1]]
        return {"answer": text, "table": ti, "cells": [list(x) for x in cells], "kind": kind,
                "cover": self.covered(q, *sets), "doc": t["doc"], "page": t["page"]}

    def cell(self, q, ti, question):
        t = self.tables[ti]
        cols, rows = self.score_table(q, ti, question)
        best = None
        for i, r in enumerate(t["rows"]):
            for c, v in enumerate(r["values"]):
                if not v:
                    continue
                s = rows[i] + cols[c + 1] - 0.01 * c - (0.6 if number(v) is None else 0)
                if best is None or s > best[0]:
                    best = (s, i, c, v)
        if best is None:
            return None
        return self.result(q, ti, [(best[1], best[2])], best[3], "cell")

    def extreme(self, q, ti, question):
        t, p = self.tables[ti], self.prep[ti]
        sign = -1 if LOW.search(question) else 1
        cols, rows = self.score_table(q, ti, question)
        n = len(t["headers"]) - 1
        if n < 1:
            return None
        asks_year = re.search(r"\b(?:which|what) (?:\w+ )?year\b", question, re.I)
        years = [c for c in range(n) if re.search(r"\b(?:19|20)\d\d\b", t["headers"][c + 1])]
        if asks_year and len(years) >= 3:
            i = max(range(len(rows)), key=lambda i: (rows[i], -i))
            vals = [(number(t["rows"][i]["values"][c]), c) for c in years]
            vals = [(sign * v, -c) for v, c in vals if v is not None]
            if not vals:
                return None
            c = -max(vals)[1]
            return self.result(q, ti, [(i, c)], t["headers"][c + 1], "extreme")
        numeric = [c for c in range(n) if sum(number(r["values"][c]) is not None for r in t["rows"]) >= 2]
        if not numeric:
            return None
        c = max(numeric, key=lambda c: (cols[c + 1], -c))
        vals = [(number(r["values"][c]), i) for i, r in enumerate(t["rows"])
                if r["label"] and not TOTAL.search(r["label"])]
        vals = [(sign * v, -i) for v, i in vals if v is not None]
        if len(vals) < 2:
            return None
        i = -max(vals)[1]
        return self.result(q, ti, [(i, c)], t["rows"][i]["label"], "extreme", [p["heads"][0]])

    def diff(self, q, ti, question):
        """Two cells that differ in one direction: same column and two rows, or same row and two columns."""
        t, p = self.tables[ti], self.prep[ti]
        cols, rows = self.score_table(q, ti, question)
        n = len(t["headers"]) - 1
        val = lambda i, c: number(t["rows"][i]["values"][c])
        best = None

        def offer(a, b, s):
            nonlocal best
            if val(*a) is None or val(*b) is None:
                return
            if best is None or s > best[0]:
                best = (s, a, b)

        top_r = sorted(range(len(rows)), key=lambda i: (-rows[i], i))[:6]
        top_c = sorted(range(n), key=lambda c: (-cols[c + 1], c))[:8]
        own = lambda x, y: sum(self.idf(w) for w in q if w in x and w not in y)
        for i in top_r:
            for c in top_c:
                for j in top_r:
                    if j != i:
                        gain = min(own(p["rows"][i], p["rows"][j]), own(p["rows"][j], p["rows"][i]))
                        if gain > 0:
                            offer((i, c), (j, c), rows[i] + rows[j] + cols[c + 1] + gain)
                for d in top_c:
                    if d != c:
                        a, b = p["heads"][c + 1], p["heads"][d + 1]
                        gain = min(own(a, b), own(b, a))
                        if gain > 0:
                            offer((i, c), (i, d), rows[i] + cols[c + 1] + cols[d + 1] + gain)
        if best is None:
            return None
        _, a, b = best
        x, y = t["rows"][a[0]]["values"][a[1]], t["rows"][b[0]]["values"][b[1]]
        places = max(decimals(x), decimals(y))
        out = f"{abs(number(x) - number(y)):,.{places}f}"
        res = self.result(q, ti, [a, b], out, "difference")
        res["parts"] = [x, y]
        return res
