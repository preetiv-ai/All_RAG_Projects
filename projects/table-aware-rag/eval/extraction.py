"""Score table extraction against the ICDAR 2013 ground truth.

Metric: adjacency relations (Goebel et al. 2013). Each pair of neighbouring non-empty
cells is one relation (text, text, direction). Relations are pooled per document, so a
missed table costs recall and an invented table costs precision.
"""
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tablerag.extract import extract_pdf  # noqa: E402

CORPUS = Path(__file__).resolve().parents[1] / "corpus"


def split(doc):
    """Odd-numbered documents are for tuning, even-numbered for the reported score."""
    return "dev" if int(re.search(r"\d+", doc).group()) % 2 else "test"


def norm(s):
    s = s.lower().replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"[\s\W_]+", "", s) or re.sub(r"\s", "", s)


def relations(cells):
    """cells: (text, r0, c0, r1, c1)."""
    at = {}
    for i, (t, r0, c0, r1, c1) in enumerate(cells):
        if norm(t):
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    at[r, c] = i
    if not at:
        return Counter()
    R, C = max(k[0] for k in at) + 1, max(k[1] for k in at) + 1
    seen = set()
    for (r, c), i in at.items():
        for dr, dc, d in ((0, 1, "h"), (1, 0, "v")):
            a, b = r + dr, c + dc
            while a < R and b < C and (a, b) not in at:
                a, b = a + dr, b + dc
            j = at.get((a, b))
            if j is not None and j != i:
                seen.add((i, j, d))
    return Counter((norm(cells[i][0]), norm(cells[j][0]), d) for i, j, d in seen)


def truth(doc):
    out = []
    for t in ET.parse(CORPUS / f"{doc}-str.xml").getroot().iter("table"):
        cells = []
        for reg in t.iter("region"):
            dr, dc = int(reg.get("row-increment") or 0), int(reg.get("col-increment") or 0)
            for c in reg.iter("cell"):
                r0, c0 = int(c.get("start-row")) + dr, int(c.get("start-col")) + dc
                r1 = int(c.get("end-row") or c.get("start-row")) + dr
                c1 = int(c.get("end-col") or c.get("start-col")) + dc
                cells.append((c.findtext("content") or "", r0, c0, max(r0, r1), max(c0, c1)))
        out.append(cells)
    return out


def ours(doc):
    return [[(c.text, c.row, c.col, c.row_end, c.col_end) for c in t.cells]
            for t in extract_pdf(CORPUS / f"{doc}.pdf", doc)["tables"]]


def plumber(settings):
    def f(doc):
        out = []
        with pdfplumber.open(CORPUS / f"{doc}.pdf") as pdf:
            for p in pdf.pages:
                for t in p.extract_tables(settings):
                    out.append([(v or "", r, c, r, c) for r, row in enumerate(t) for c, v in enumerate(row)])
        return out
    return f


METHODS = {
    "ours": ours,
    "pdfplumber (lines)": plumber({}),
    "pdfplumber (text)": plumber({"vertical_strategy": "text", "horizontal_strategy": "text"}),
}


def score(job):
    doc, name = job
    gt, pr = Counter(), Counter()
    for t in truth(doc):
        gt += relations(t)
    for t in METHODS[name](doc):
        pr += relations(t)
    hit = sum((gt & pr).values())
    return doc, name, hit, sum(gt.values()), sum(pr.values())


def summary(rows):
    """Mean of per-document precision and recall, as in the competition."""
    P = sum(h / p if p else 0 for h, g, p in rows) / len(rows)
    R = sum(h / g if g else 0 for h, g, p in rows) / len(rows)
    return P, R, 2 * P * R / (P + R) if P + R else 0


def main():
    docs = sorted(p.stem for p in CORPUS.glob("*.pdf"))
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = ["ours"] if "--ours" in sys.argv else list(METHODS)
    if which != "all":
        docs = [d for d in docs if split(d) == which]
    with Pool() as pool:
        res = pool.map(score, [(d, n) for n in names for d in docs], chunksize=1)
    if "-v" in sys.argv:
        for d, n, h, g, p in sorted(res, key=lambda r: r[2] / max(r[3], 1)):
            if n == "ours":
                print(f"{d:9} P {h / p if p else 0:.2f} R {h / g:.2f}  truth {g} found {p}")
    for s in (["dev", "test"] if which == "all" else [which]):
        for n in names:
            P, R, F = summary([(h, g, p) for d, m, h, g, p in res if m == n and split(d) == s])
            print(f"{s:5} {n:20} P {P:.3f}  R {R:.3f}  F1 {F:.3f}")


if __name__ == "__main__":
    main()
