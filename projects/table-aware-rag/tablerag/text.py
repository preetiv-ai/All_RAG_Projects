"""Tokenising and BM25. docs/engine.js mirrors this file; tests check they agree."""
import math
import re
from collections import Counter

STOP = set("""a an the of in on at to for by with and or is are was were be been did do does how what which who
whom that this there from as it its has have had than between into when where many much will would per any
some their they his her these those s""".split())
TOKEN = re.compile(r"\d+(?:[.,/\-_]\d+)*|[a-zà-ÿ]+")


def stem(w):
    for suf, keep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: -len(suf)] + keep
    return w


def tokens(s):
    s = re.sub(r"[‐‑‒–—−]", "-", s.lower()).replace("’", "'")
    s = re.sub(r"(\d)\s*-\s*(\d)", r"\1-\2", s)
    out = []
    for t in TOKEN.findall(s):
        if t[0].isdigit():
            out.append(t.replace(",", ""))
        elif t not in STOP:
            out.append(stem(t))
    return out


class BM25:
    def __init__(self, docs, k1=1.4, b=0.6):
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.top = math.log(1 + (n + 0.5) / 0.5)
        self.k1, self.b = k1, b
        self.post = {}
        for i, t in enumerate(self.tf):
            for w in t:
                self.post.setdefault(w, []).append(i)

    def scores(self, query):
        out = {}
        for w in dict.fromkeys(tokens(query)):
            for i in self.post.get(w, ()):
                f = self.tf[i][w]
                out[i] = out.get(i, 0) + self.idf[w] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out

    def rank(self, query, k=50):
        s = self.scores(query)
        return sorted(s, key=lambda i: (-s[i], i))[:k]
