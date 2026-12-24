"""Turn PDF pages into tables (with header paths and row labels) plus the prose around them.

Two routes to a table:
  ruled       the PDF draws a full grid, so the grid gives the cells
  whitespace  no grid (most government tables), so columns are found from the
              vertical gutters that stay empty down the block of lines
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from itertools import product
from statistics import median

import pdfplumber

NUM = re.compile(
    r"^[<>≤≥~±(\[]*[-–−+]?\s*[$€£¥]?\s*\d[\d\s.,]*\s*(?:%|percent|million|billion|m|bn)?[)\]]*[*†‡§¶!#a-e\d]{0,3}$", re.I)
BLANKISH = re.compile(r"^(?:[-–—−.…*†‡#]+|n/?a|n\.a\.|na|—\(?\d?\)?|\(\d\)|x)$", re.I)
YEAR = re.compile(r"^(?:19|20)\d\d(?:\s*[-–/]\s*(?:\d{2}|\d{4}))?[*†‡\d]?$")
CAPTION = re.compile(r"^(?:table|exhibit|figure|appendix|tableau)\b[\s.]*[A-Z]{0,3}[\d.\-]*", re.I)
NOTE = re.compile(r"^(?:source|note|notes|sources)\b\s*[:.]", re.I)


def is_num(s: str) -> bool:
    return bool(NUM.match(s.strip())) or bool(BLANKISH.match(s.strip()))


@dataclass
class Cell:
    text: str
    row: int
    col: int
    row_end: int
    col_end: int
    bbox: tuple = ()


@dataclass
class Table:
    page: int
    bbox: tuple
    route: str
    cells: list
    n_rows: int
    n_cols: int
    n_header: int = 1
    caption: str = ""
    note: str = ""
    id: str = ""
    doc: str = ""
    headers: list = field(default_factory=list)   # header path per column
    contents: bool = False
    rows: list = field(default_factory=list)      # {"label","group","values":[...]}

    def grid(self):
        g = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for c in self.cells:
            for r in range(c.row, c.row_end + 1):
                for k in range(c.col, c.col_end + 1):
                    g[r][k] = c.text
        return g

    def to_dict(self):
        d = asdict(self)
        d.pop("cells")
        return d


# ---------------------------------------------------------------- lines and segments

class Seg:
    __slots__ = ("x0", "x1", "top", "bottom", "text", "size", "words", "prose")

    def __init__(self, words):
        self.words = words
        self.x0, self.x1 = words[0]["x0"], words[-1]["x1"]
        self.top = min(w["top"] for w in words)
        self.bottom = max(w["bottom"] for w in words)
        self.size = median(w["bottom"] - w["top"] for w in words)
        self.text = " ".join(w["text"] for w in words)
        self.prose = False


class Line:
    def __init__(self, segs):
        self.segs = segs
        self.top = min(s.top for s in segs)
        self.bottom = max(s.bottom for s in segs)
        self.size = median(s.size for s in segs)

    @property
    def text(self):
        return " ".join(s.text for s in self.segs)


def page_lines(page, vrules):
    words = [w for w in page.extract_words(x_tolerance=2, y_tolerance=2, keep_blank_chars=False)
             if w["upright"]]
    if not words:
        return []
    words.sort(key=lambda w: (w["bottom"], w["x0"]))
    base = median(w["bottom"] - w["top"] for w in words)
    rows = []
    for w in words:
        mid = (w["top"] + w["bottom"]) / 2
        for r in reversed(rows[-4:]):
            if abs(r["mid"] - mid) < 0.38 * base:
                r["w"].append(w)
                break
        else:
            rows.append({"mid": mid, "w": [w]})
    rows.sort(key=lambda r: r["mid"])
    # superscripts and slightly raised marks sit on their own "row": fold them in
    out = []
    for r in rows:
        ws = sorted(r["w"], key=lambda w: w["x0"])
        segs, cur = [], [ws[0]]
        for a, b in zip(ws, ws[1:]):
            size = max(a["bottom"] - a["top"], b["bottom"] - b["top"])
            gap = b["x0"] - a["x1"]
            limit = 0.72 * size
            if is_num(a["text"]) and is_num(b["text"]):
                limit = 0.42 * size
            ruled = any(a["x1"] - 1 <= v[0] <= b["x0"] + 1 and v[1] <= a["bottom"] and v[2] >= a["top"]
                        for v in vrules)
            if gap > limit or ruled:
                segs.append(Seg(cur))
                cur = [b]
            else:
                cur.append(b)
        segs.append(Seg(cur))
        out.append(Line(segs))
    return out


def rules(page):
    """Thin rects and lines as horizontal (y,x0,x1) and vertical (x,top,bottom) rules."""
    h, v = [], []
    for o in page.lines + page.rects:
        w, t = o["x1"] - o["x0"], o["bottom"] - o["top"]
        if t <= 2.5 and w > 12:
            h.append(((o["top"] + o["bottom"]) / 2, o["x0"], o["x1"]))
        elif w <= 2.5 and t > 6:
            v.append(((o["x0"] + o["x1"]) / 2, o["top"], o["bottom"]))
    return h, v


# ---------------------------------------------------------------- whitespace route

def mark_prose(lines, width):
    """Body text beside or between tables: long runs of words, stacked and left-aligned."""
    def wordy(s):
        n = len(s.words)
        return n >= 6 and sum(is_num(w["text"]) for w in s.words) / n < 0.4 and (s.x1 - s.x0) > 0.24 * width

    def scan():
        for i, l in enumerate(lines):
            for s in l.segs:
                if not wordy(s):
                    continue
                near = sum(any(abs(t.x0 - s.x0) < 2.5 * s.size and wordy(t) for t in lines[j].segs)
                           for j in range(max(0, i - 4), min(len(lines), i + 5)) if j != i)
                s.prose = near >= 3

    scan()
    # split segments where a table row runs straight into the neighbouring text column
    edges = Counter(round(s.x0) for l in lines for s in l.segs if s.prose)
    edges = [x for x, n in edges.items() if n >= 4]
    for l in lines:
        segs = []
        for s in l.segs:
            cut = next((k for k in range(1, len(s.words))
                        if any(abs(s.words[k]["x0"] - e) < 1.2 for e in edges)
                        and is_num(s.words[k - 1]["text"])
                        and s.words[k]["x0"] - s.words[k - 1]["x1"] > 0.25 * s.size), None)
            segs += [s] if cut is None or s.prose else [Seg(s.words[:cut]), Seg(s.words[cut:])]
        l.segs = segs
    scan()
    # short last lines of paragraphs share the column's left edge
    for i, l in enumerate(lines):
        for s in l.segs:
            if s.prose or is_num(s.text) or not any(abs(s.x0 - e) < 1.2 for e in edges):
                continue
            around = [t for j in range(max(0, i - 3), min(len(lines), i + 4)) for t in lines[j].segs
                      if t.prose and abs(t.x0 - s.x0) < 1.5]
            touching = any(max(t.top - s.bottom, s.top - t.bottom) < 0.7 * s.size for t in around)
            if len(around) >= 2 and touching and len(l.segs) > 1:
                s.prose = True


TITLE = re.compile(r"^(?:table|exhibit|figure)\s+(?:[A-Z]{0,3}[.\-]?\d|[IVX]+\b)", re.I)


def blocks(lines):
    """Group lines that could form a table."""
    out, cur, loose = [], [], []

    def close():
        nonlocal cur, loose
        if cur:
            out.append(cur)
        cur, loose = [], []

    for l in lines:
        segs = [s for s in l.segs if not s.prose]
        if not segs:
            continue                    # the vertical gap decides whether the block ends
        view = Line(segs)
        prev = loose[-1] if loose else (cur[-1] if cur else None)
        if prev is not None and view.top - prev.bottom > 2.3 * max(view.size, prev.size):
            close()
        if len(segs) >= 2:
            if TITLE.match(view.text) and not any(is_num(s.text) for s in segs[1:]):
                close()
                continue
            cur += loose + [view]
            loose = []
        elif cur:
            if NOTE.match(view.text) or TITLE.match(view.text):
                close()
                continue
            loose.append(view)
            if len(loose) > 3:
                close()
    close()
    return [b for b in out if sum(len(l.segs) >= 2 for l in b) >= 2]


def find_columns(block):
    counts = [len(l.segs) for l in block]
    top = max(counts)
    common = [c for c in counts if c >= 2]
    need = max(2, 0.5 * median(sorted(common)[len(common) // 2:]))
    body = [l for l in block if len(l.segs) >= need]
    size = median(l.size for l in block)
    lo = min(s.x0 for l in block for s in l.segs)
    hi = max(s.x1 for l in block for s in l.segs)
    n = int(hi - lo) + 2
    cover = [0] * n
    for l in body:
        for s in l.segs:
            for x in range(int(s.x0 - lo), int(s.x1 - lo) + 1):
                cover[x] += 1
    allow = 0 if len(body) < 8 else max(1, int(0.07 * len(body)))
    cols, start = [], None
    gap = 0
    for x in range(n):
        if cover[x] > allow:
            if start is None:
                start = x
            elif gap >= 0.3 * size and gap > 0:
                cols.append((start + lo, x - gap + lo))
                start = x
            gap = 0
        else:
            gap += 1
    if start is not None:
        cols.append((start + lo, n - gap + lo))
    # tolerate a few stray lines, but never let that invent a column with nothing in it
    keep = []
    for a, b in cols:
        hits = sum(any(min(s.x1, b) - max(s.x0, a) > 0.3 * (s.x1 - s.x0) for s in l.segs) for l in block)
        if hits >= 1:
            keep.append((a, b))
    return keep, top


def assign(seg, cols):
    hit = [i for i, (a, b) in enumerate(cols)
           if min(seg.x1, b) - max(seg.x0, a) > min(2.0, 0.25 * (seg.x1 - seg.x0))]
    if not hit:
        mid = (seg.x0 + seg.x1) / 2
        hit = [min(range(len(cols)), key=lambda i: min(abs(cols[i][0] - mid), abs(cols[i][1] - mid)))]
    return hit[0], hit[-1]


def split_by_columns(seg, cols):
    """A segment whose words fall cleanly into several columns was joined by a narrow gap."""
    a, b = assign(seg, cols)
    if a == b or len(seg.words) < 2:
        return [seg]
    groups = []
    for w in seg.words:
        fake = Seg([w])
        c0, c1 = assign(fake, cols)
        if c0 != c1:
            return [seg]
        if groups and groups[-1][0] == c0:
            groups[-1][1].append(w)
        else:
            groups.append((c0, [w]))
    for (_, g1), (_, g2) in zip(groups, groups[1:]):
        if g2[0]["x0"] - g1[-1]["x1"] < 0.33 * seg.size:
            return [seg]
    if len(groups) < 2 or not any(is_num(" ".join(w["text"] for w in g)) for _, g in groups[1:]):
        return [seg]
    return [Seg(g) for _, g in groups]


def row_kind(row):
    """row: {col: text}."""
    cols = [c for c in row if c[0] > 0 or c[1] > 0]
    vals = [row[c] for c in cols if c[0] > 0]
    if not vals:
        return "label"
    if all(YEAR.match(v) for v in vals):
        return "head"
    nums = sum(is_num(v) and not YEAR.match(v) for v in vals)
    if not nums and any(YEAR.match(v) for v in vals):
        return "head"
    return "data" if nums >= 0.5 * len(vals) else "text"


def build_whitespace(block, page_no, hrules):
    cols, _ = find_columns(block)
    if len(cols) < 2:
        return None
    rows = []
    for l in block:
        cells = {}
        for s in l.segs:
            for p in split_by_columns(s, cols):
                key = assign(p, cols)
                over = [k for k in cells if not (k[1] < key[0] or k[0] > key[1])]
                for k in over:
                    old = cells.pop(k)
                    key = (min(k[0], key[0]), max(k[1], key[1]))
                    p = Seg(sorted(old.words + p.words, key=lambda w: w["x0"]))
                cells[key] = p
        rows.append({"cells": cells, "top": l.top, "bottom": l.bottom, "size": l.size})

    texts = [{k: s.text for k, s in r["cells"].items()} for r in rows]
    kinds = [row_kind(t) for t in texts]
    data = [i for i, k in enumerate(kinds) if k == "data"]
    x0, x1 = cols[0][0], cols[-1][1]
    spans = sorted({round(h[0], 1) for h in hrules
                    if h[1] < x1 and h[2] > x0 and rows[0]["top"] - 6 < h[0] < rows[-1]["bottom"] + 6})

    def ruled_between(a, b):
        ya, yb = (a["top"] + a["bottom"]) / 2, (b["top"] + b["bottom"]) / 2
        return any(ya < y < yb for y in spans)

    gaps = [b["top"] - a["bottom"] for a, b in zip(rows, rows[1:])]
    boxed = len(rows) > 3 and sum(ruled_between(a, b) for a, b in zip(rows, rows[1:])) >= 0.3 * len(rows) \
        and any(not ruled_between(a, b) for a, b in zip(rows, rows[1:]))
    first = data[0] if data else (1 if len(rows) > 1 else 0)
    # label-only lines right above the first data row belong to the body, not the header
    while first > 1 and kinds[first - 1] == "label" and (0, 0) in texts[first - 1] and len(texts[first - 1]) == 1 \
            and any(k != "label" for k in kinds[:first - 1]):
        first -= 1

    # decide which lines join the row above
    join = [False] * len(rows)
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        ta, tb = texts[i - 1], texts[i]
        tight = gaps[i - 1] < 0.62 * max(a["size"], b["size"])
        if ruled_between(a, b):
            continue
        if boxed:
            join[i] = tight or gaps[i - 1] < 1.0 * b["size"]
            continue
        if not tight:
            continue
        la, lb = ta.get((0, 0), ""), tb.get((0, 0), "")
        if i < first:                                        # wrapped header text
            spanning = any(k[0] != k[1] for k in list(ta) + list(tb))
            join[i] = not spanning and any(k in ta for k in tb)
            continue
        if i == first:
            continue
        if kinds[i] == "label" and lb and (lb[0].islower() or lb[0] == "(") and la:
            join[i] = True
        elif kinds[i] != "data" and not lb and kinds[i - 1] != "label":
            join[i] = True
        elif kinds[i - 1] == "label" and la and lb and (lb[0].islower() or la.endswith((",", "-", " and", " of", " or", " the"))):
            join[i] = True
        elif kinds[i] in ("data", "text") and not lb and kinds[i - 1] == "label" and la:
            nxt = texts[i + 1].get((0, 0), "") if i + 1 < len(rows) else ""
            if nxt and kinds[i + 1] == "label" and (nxt[0].islower() or nxt[0] == "("):
                join[i] = True
    cells, r = [], -1
    head_rows = 0
    grid = []
    for i, row in enumerate(rows):
        if not join[i] or not grid:
            grid.append({})
            r += 1
            if i < first:
                head_rows = r + 1
        for k, s in row["cells"].items():
            over = [q for q in grid[r] if not (q[1] < k[0] or q[0] > k[1])]
            segs = [s]
            key = k
            for q in over:
                segs = grid[r].pop(q) + segs
                key = (min(q[0], key[0]), max(q[1], key[1]))
            grid[r][key] = segs
    for r, g in enumerate(grid):
        for (a, b), segs in sorted(g.items()):
            box = (min(s.x0 for s in segs), min(s.top for s in segs), max(s.x1 for s in segs), max(s.bottom for s in segs))
            text = ""
            for s in segs:
                text = (text[:-1] + s.text) if text.endswith("-") and s.text[:1].islower() else f"{text} {s.text}".strip()
            cells.append(Cell(text, r, a, r, b, box))
    if len(grid) < 2:
        return None
    t = Table(page_no, (min(c.bbox[0] for c in cells), rows[0]["top"], max(c.bbox[2] for c in cells), rows[-1]["bottom"]),
              "whitespace", cells, len(grid), len(cols), max(1, min(head_rows, len(grid) - 1)))
    strip_leaders(t)
    widen_headers(t, hrules, cols)
    return t if plausible(t) else None


def plausible(t):
    """Reject prose set in columns, contents pages and chart axis labels."""
    filled = [c for c in t.cells if c.text]
    if len(filled) < 6 or t.n_rows < 2 or t.n_cols < 2:
        return False
    words = [len(c.text.split()) for c in filled]
    nums = sum(is_num(c.text) for c in filled) / len(filled)
    full = len({(c.row, k) for c in filled for k in range(c.col, c.col_end + 1)}) / (t.n_rows * t.n_cols)
    if full < 0.35:
        return False
    if nums < 0.1 and (median(words) > 6 or t.n_rows < 3):
        return False
    lower = sum(c.text[0].islower() for c in filled) / len(filled)
    if nums < 0.2 and lower > 0.3 and median(words) >= 3:
        return False
    if axis_ticks(t):
        return False
    letters = sum(any(ch.isalpha() for ch in c.text) for c in filled)
    if letters < 2:
        return False
    first = [c for c in filled if c.col == 0]
    bullets = sum(bool(re.match(r"^(?:[•▪●◦·–\-*]|\(cid:\d+\)|\d{1,2}[.)]?|[a-z][.)])$", c.text)) for c in first)
    if t.n_cols == 2 and first and bullets / len(first) > 0.5:
        return False
    if t.contents:
        return False
    return True


LEADER = re.compile(r"\s*(?:\.\s?){4,}\s*")


def strip_leaders(t):
    """Dot leaders link a label to its value. A contents page uses them too, in two columns."""
    n = 0
    for c in t.cells:
        new = LEADER.sub(" ", c.text).strip()
        n += new != c.text
        c.text = new
    t.cells = [c for c in t.cells if c.text]
    last = [c.text for c in t.cells if c.col == t.n_cols - 1]
    t.contents = n > 0.4 * t.n_rows and t.n_cols == 2 and all(re.match(r"^\d{1,3}$", v) for v in last)


def widen_headers(t, hrules, cols):
    """A header centred over several columns only touches the middle ones; give it all of them."""
    H = t.n_header
    if H < 2:
        return
    leaf = [""] * t.n_cols
    for c in t.cells:
        if c.row < H and c.col == c.col_end:
            leaf[c.col] = c.text
    for r in range(H - 1):
        row = sorted((c for c in t.cells if c.row == r), key=lambda c: c.col)
        for i, c in enumerate(row):
            if c.col == 0:
                continue
            left = row[i - 1].col_end + 1 if i else 1
            right = row[i + 1].col - 1 if i + 1 < len(row) else t.n_cols - 1
            lo, hi = c.col, c.col_end
            under = [h for h in hrules if -2 < h[0] - c.bbox[3] < 0.9 * (c.bbox[3] - c.bbox[1])
                     and h[1] <= c.bbox[0] + 2 and h[2] >= c.bbox[2] - 2]
            if under:
                h = min(under, key=lambda h: h[2] - h[1])
                hit = [k for k, (a, b) in enumerate(cols) if min(b, h[2]) - max(a, h[1]) > 0.5 * (b - a)]
                if hit and len(hit) < t.n_cols:
                    lo, hi = min(lo, max(left, hit[0])), max(hi, min(right, hit[-1]))
            if (lo, hi) == (c.col, c.col_end):
                for p in range(2, t.n_cols // 2 + 1):       # repeating sub-headers: no., rate, no., rate
                    s = (t.n_cols - 1) % p + 1
                    body = leaf[s:]
                    if len(body) >= 2 * p and all(body[j] and body[j] == body[j % p] for j in range(len(body))):
                        g0 = s + (c.col - s) // p * p
                        g1 = s + (c.col_end - s) // p * p + p - 1
                        if c.col >= s and g0 >= left and g1 <= right:
                            lo, hi = g0, g1
                        break
            c.col, c.col_end = lo, hi
        centre_spans(row, t.n_cols, cols)


def centre_spans(row, n_cols, cols):
    """No rule and no repeating pattern: share the columns out so each header sits centred."""
    heads = [c for c in row if c.col > 0]
    covered = sum(c.col_end - c.col + 1 for c in heads)
    if not heads or covered > 0.5 * (n_cols - 1) or len({c.text for c in heads}) < len(heads):
        return
    cuts = [range(a.col_end + 1, b.col + 1) for a, b in zip(heads, heads[1:])]
    starts, ends = range(1, heads[0].col + 1), range(heads[-1].col_end, n_cols)
    size = len(starts) * len(ends)
    for c in cuts:
        size *= max(1, len(c))
    if size > 20000:
        return
    best = None
    for lo in starts:
        for mid in product(*cuts):
            for hi in ends:
                edges = [lo, *mid, hi + 1]
                spans = [(a, b - 1) for a, b in zip(edges, edges[1:])]
                off = [abs((cols[a][0] + cols[b][1]) / 2 - (c.bbox[0] + c.bbox[2]) / 2)
                       for (a, b), c in zip(spans, heads)]
                free = n_cols - 1 - (hi - lo + 1)
                cost = (sum(off) + 4 * free, spans, off)
                if best is None or cost[0] < best[0]:
                    best = cost
    width = median(b - a for a, b in cols)
    if max(best[2]) < max(12, 0.5 * width):
        for (a, b), c in zip(best[1], heads):
            c.col, c.col_end = a, b



# ---------------------------------------------------------------- ruled route

def build_ruled(page, page_no):
    out = []
    words = [w for w in page.extract_words(x_tolerance=2, y_tolerance=2) if w["upright"]]
    for ft in page.find_tables({"vertical_strategy": "lines", "horizontal_strategy": "lines",
                                "snap_tolerance": 3, "join_tolerance": 3, "intersection_tolerance": 4}):
        boxes = [c for c in ft.cells if c]
        X0, Y0, X1, Y1 = ft.bbox
        inside = [w for w in words if X0 - 2 < (w["x0"] + w["x1"]) / 2 < X1 + 2
                  and Y0 - 1 < (w["top"] + w["bottom"]) / 2 < Y1 + 1]
        if not inside or labels_outside(words, ft.bbox):
            continue
        xs = snap(sorted({round(v, 1) for c in boxes for v in (c[0], c[2])}))
        ys = snap(sorted({round(v, 1) for c in boxes for v in (c[1], c[3])}))
        # shading edges can cut through words; those are not column borders
        xs = [x for i, x in enumerate(xs) if i in (0, len(xs) - 1) or not cuts_words(x, inside, boxes)]
        if len(xs) < 3 or len(ys) < 3:
            continue
        slots = {}
        for bx in boxes:
            c0, c1 = nearest(xs, bx[0]), nearest(xs, bx[2]) - 1
            if xs[c0] > bx[0] + 3:
                c0 -= 1
            r0, r1 = nearest(ys, bx[1]), nearest(ys, bx[3]) - 1
            c1, r1 = max(c0, c1), max(r0, r1)
            slots[r0, c0, r1, c1] = bx
        cells = []
        for (r0, c0, r1, c1) in slots:
            box = (xs[c0], ys[r0], xs[min(c1 + 1, len(xs) - 1)], ys[min(r1 + 1, len(ys) - 1)])
            ws = [w for w in inside if box[0] - 1 <= (w["x0"] + w["x1"]) / 2 < box[2] + 1
                  and box[1] - 1 <= (w["top"] + w["bottom"]) / 2 < box[3] + 1]
            inside = [w for w in inside if not any(w is q for q in ws)]
            cells.append(Cell(text_of(ws), r0, c0, r1, c1, box))
        bad = 0
        for c in cells:
            nums = [w for w in c.text.split() if is_num(w) and len(w) < 14]
            wide = c.col_end - c.col >= 2 or c.row_end - c.row >= 3
            if len(nums) >= 3 and (wide or len(nums) >= 0.7 * len(c.text.split())):
                bad += 1
        cells = drop_empty(cells)
        filled = [c for c in cells if c.text]
        if not filled:
            continue
        nr, nc = max(c.row_end for c in cells) + 1, max(c.col_end for c in cells) + 1
        top = [c for c in filled if c.row == 0]
        title = ""
        if len(top) == 1 and nr > 3 and nc > 1 and top[0].col_end == nc - 1 and top[0].row_end == 0:
            title = top[0].text
            cells = [c for c in cells if c.row > 0]
            for c in cells:
                c.row, c.row_end = c.row - 1, c.row_end - 1
            nr -= 1
        if nr < 2 or nc < 2 or bad or len(filled) < 6 or len(filled) < 0.5 * len(cells):
            continue
        t = Table(page_no, tuple(ft.bbox), "ruled", cells, nr, nc, caption=title)
        t.n_header = ruled_header(t)
        merge_split_columns(t)
        if not axis_ticks(t):
            out.append(t)
    return out


def text_of(ws):
    """Words in reading order, joining lines and hyphenated breaks."""
    ws = sorted(ws, key=lambda w: (round((w["top"] + w["bottom"]) / 2), w["x0"]))
    lines = []
    for w in ws:
        mid = (w["top"] + w["bottom"]) / 2
        if lines and abs(lines[-1][0] - mid) < 0.4 * (w["bottom"] - w["top"]):
            lines[-1][1].append(w)
        else:
            lines.append([mid, [w]])
    text = ""
    for _, l in lines:
        s = " ".join(w["text"] for w in sorted(l, key=lambda w: w["x0"]))
        text = text[:-1] + s if text.endswith("-") and len(text) > 1 and s[:1].islower() else f"{text} {s}".strip()
    return text


def cuts_words(x, words, boxes):
    n = 0
    for w in words:
        if w["x0"] + 1.5 < x < w["x1"] - 1.5:
            mid = (w["top"] + w["bottom"]) / 2
            if any(b[1] <= mid <= b[3] and (abs(b[0] - x) < 3 or abs(b[2] - x) < 3) for b in boxes):
                n += 1
    return n >= 1


def labels_outside(words, bbox):
    """Row labels printed left of the grid mean the grid is only part of the table."""
    X0, Y0, X1, Y1 = bbox
    left, rows = set(), set()
    for w in words:
        mid = (w["top"] + w["bottom"]) / 2
        if Y0 < mid < Y1:
            if X0 < w["x0"] < X1:
                rows.add(round(mid / 4))
            elif w["x1"] < X0 + 1 and X0 - w["x1"] < 160:
                left.add(round(mid / 4))
    return len(rows) >= 3 and len(left & rows) >= 0.5 * len(rows)


def axis_ticks(t):
    """Chart axes read as tables: evenly spaced numbers and nothing else numeric."""
    g = t.grid()
    ticks = other = 0
    for k in range(t.n_cols):
        vals = []
        for row in g:
            v = row[k].replace(",", "").replace("%", "").strip()
            if re.match(r"^-?\d+(\.\d+)?$", v):
                vals.append(float(v))
        if len(vals) >= 4 and len({round(b - a, 4) for a, b in zip(vals, vals[1:])}) == 1 and vals[0] != vals[1]:
            ticks += len(vals)
        else:
            other += len(vals)
    return ticks >= 4 and other <= 0.4 * ticks


def snap(vals, tol=3):
    out = []
    for v in vals:
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def nearest(vals, x):
    return min(range(len(vals)), key=lambda i: abs(vals[i] - x))


def drop_empty(cells):
    """Remove grid rows and columns that carry no text (decorative rules)."""
    for axis in ("row", "col"):
        n = max(getattr(c, axis + "_end") for c in cells) + 1
        used = [False] * n
        for c in cells:
            if c.text:
                used[getattr(c, axis)] = True
        new = [sum(used[:i + 1]) - 1 for i in range(n)]
        kept = []
        for c in cells:
            a, b = getattr(c, axis), getattr(c, axis + "_end")
            idx = [i for i in range(a, b + 1) if used[i]]
            if not idx:
                continue
            setattr(c, axis, new[idx[0]])
            setattr(c, axis + "_end", new[idx[-1]])
            kept.append(c)
        cells = kept
        if not cells:
            break
    return cells


def ruled_header(t):
    g = t.grid()
    for r, row in enumerate(g[:-1]):
        d = {(i, i): v for i, v in enumerate(row) if v}
        if r > 0 and row_kind(d) == "data":
            return r
        if r == 0 and row_kind(d) == "data":
            return 1
    return 1


# ---------------------------------------------------------------- meaning: header paths and row labels

def merge_split_columns(t):
    """Double rules and shading leave slivers: join neighbours that never hold different text."""
    k = 0
    while k < t.n_cols - 1 and t.n_cols > 2:
        g = t.grid()
        clash = any(r[k] and r[k + 1] and r[k] != r[k + 1] for r in g)
        shared = any(c.row >= t.n_header and c.text and c.col <= k and c.col_end >= k + 1 and c.col_end - c.col < t.n_cols - 1 for c in t.cells)
        leaf = [next((g[r][q] for r in range(t.n_header - 1, -1, -1) if g[r][q]), "") for q in (k, k + 1)]
        blank = any(not any(r[q] for r in g) for q in (k, k + 1))
        if clash or not (shared or blank) or (leaf[0] and leaf[1] and leaf[0] != leaf[1]):
            k += 1
            continue
        for c in t.cells:
            if c.col > k:
                c.col -= 1
            if c.col_end > k:
                c.col_end -= 1
        t.n_cols -= 1


def interpret(t):
    g = t.grid()
    H = t.n_header
    spanning = {(c.row, k): c for c in t.cells for k in range(c.col, c.col_end + 1)}
    full = {c.row: c.text for c in t.cells if c.row < H and c.col == 0 and c.col_end == t.n_cols - 1 and t.n_cols > 1}
    t.headers = []
    for k in range(t.n_cols):
        path = []
        for r in range(H):
            c = spanning.get((r, k))
            if c and c.text and c.text not in path and r not in full:
                path.append(c.text)
        t.headers.append(" > ".join(path))
    # a second label column ("Count" / "%") sits under the same header as the first
    n_label = 1
    while n_label < t.n_cols - 1 and t.headers[0] and t.headers[n_label] == t.headers[0]:
        n_label += 1
    t.rows, first, stack = [], "", []
    group = full.get(H - 1, "") if H > 1 else ""
    for r in range(H, t.n_rows):
        filled = [c for c in t.cells if c.row <= r <= c.row_end and c.text]
        if not filled:
            continue
        if len(filled) == 1 and t.n_cols > 1 and (filled[0].col == 0 or filled[0].col_end > filled[0].col) \
                and not is_num(filled[0].text):
            group, stack = filled[0].text, []
            continue
        parent = ""
        if t.route == "whitespace" and n_label == 1:
            x = next((c.bbox[0] for c in filled if c.col == 0 and c.col_end == 0), None)
            wordy = x is not None and re.match(r"^[A-Za-z]{2}", g[r][0]) and not re.match(r"(?i)total\b", g[r][0])
            if wordy:                       # an indented label belongs to the row it sits under
                stack = [s for s in stack if s[0] < x - 4]
                parent = stack[-1][1] if stack else ""
                stack.append((x, g[r][0]))
        if n_label > 1:                     # the first label is printed once for several rows
            first = g[r][0] or first
            g[r][0] = first
        label = " / ".join(dict.fromkeys(v for v in g[r][:n_label] if v))
        t.rows.append({"label": label, "group": " > ".join(v for v in (group, parent) if v), "values": g[r][n_label:]})
    t.headers = [t.headers[0]] + t.headers[n_label:]
    return t


def attach_text(t, lines, tables):
    """Caption: the nearest 'Table 3 ...' line above, else the closest short line above."""
    others = [o.bbox for o in tables if o is not t]
    lines = [l for l in lines if not any(
        overlap((l.segs[0].x0, l.top, l.segs[-1].x1, l.bottom), b) > 0.6 for b in others)]
    above = [l for l in lines if l.bottom <= t.bbox[1] + 2 and t.bbox[1] - l.bottom < 90]
    above.sort(key=lambda l: -l.bottom)
    cap = []
    for i, l in enumerate(above[:7]):
        if CAPTION.match(l.text):
            cap = [x.text for x in reversed(above[:i + 1])]
            break
    if not cap:
        for l in above[:2]:
            if len(l.text.split()) <= 16 and not (cap and l.bottom < above[0].bottom - 30):
                cap.insert(0, l.text)
    t.caption = re.sub(r"\s+", " ", " ".join(cap + ([t.caption] if t.caption else [])))[:300]
    below = sorted((l for l in lines if l.top >= t.bbox[3] - 2 and l.top - t.bbox[3] < 60), key=lambda l: l.top)
    for i, l in enumerate(below[:3]):
        if NOTE.match(l.text):
            t.note = " ".join(x.text for x in below[i:i + 3])[:300]
            break


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def extract_page(page, page_no):
    page = page.dedupe_chars()
    h, v = rules(page)
    lines = page_lines(page, v)
    tables = build_ruled(page, page_no)
    free = []
    for l in lines:
        segs = [s for s in l.segs
                if not any(overlap((s.x0, s.top, s.x1, s.bottom), t.bbox) > 0.5 for t in tables)]
        if segs:
            free.append(Line(segs))
    mark_prose(free, page.width)
    for b in blocks(free):
        t = build_whitespace(b, page_no, h)
        if t:
            tables.append(t)
    tables.sort(key=lambda t: t.bbox[1])
    for t in tables:
        attach_text(t, lines, tables)
        interpret(t)
    prose = []
    for l in lines:
        segs = [s for s in l.segs
                if not any(overlap((s.x0, s.top, s.x1, s.bottom), t.bbox) > 0.5 for t in tables)]
        if segs:
            prose.append(" ".join(s.text for s in segs))
    return tables, "\n".join(prose)


def extract_pdf(path, doc_id):
    tables, prose, raw = [], [], []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            ts, text = extract_page(page, i)
            for j, t in enumerate(ts, 1):
                t.doc, t.id = doc_id, f"{doc_id}-p{i}-t{j}"
            tables += ts
            prose.append(text)
            raw.append(page.dedupe_chars().extract_text(x_tolerance=2) or "")
    return {"doc": doc_id, "tables": tables, "prose": prose, "raw": raw}
