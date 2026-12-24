"""Score the no-model answerer. Usage: lookup_eval.py dev|test [-v] [--bm25]"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tablerag.index import Embedder, Searcher, build, load, save  # noqa: E402
from tablerag.lookup import Lookup  # noqa: E402

INDEX = ROOT / "data/index.json"


def norm(s):
    s = re.sub(r"[‐‑‒–—−]", "-", s.lower())
    s = re.sub(r"(?<=\d)[, ](?=\d{3}\b)", "", s)
    return re.sub(r"\s+", " ", re.sub(r"[$€£%()*†‡]", " ", s)).strip(" .")


def right(answer, gold):
    """The gold value has to appear as a whole token, so 23 does not match 230 or 1.23."""
    a = norm(answer)
    return any(re.search(rf"(?<![\w.]){re.escape(norm(g))}(?!\w|\.\d)", a) for g in gold)


def split(doc):
    return "dev" if int(re.search(r"\d+", doc).group()) % 2 else "test"


def questions(which):
    return [q for q in json.loads((ROOT / "eval/questions.json").read_text()) if which == "all" or split(q["doc"]) == which]


def get_index():
    if not INDEX.exists():
        save(build(ROOT / "corpus"), INDEX)
    return load(INDEX)


def run(which, dense=True, verbose=False):
    ix = get_index()
    s = Searcher(ix["chunks"], Embedder(ROOT / "models/minilm") if dense else None)
    look = Lookup(ix["tables"], s.bm25)
    good, shown = {}, []
    for q in questions(which):
        hits = [ix["chunks"][i] for i in s.rank(q["question"])]
        a = look.answer(q["question"], [(h["table"], h["row"]) for h in hits if "table" in h])
        ok = bool(a) and a["doc"] == q["doc"] and right(a["answer"], q["answers"])
        good.setdefault(q["kind"], []).append(ok)
        shown.append((ok, bool(a and a["sure"])))
        if verbose and not ok:
            print(q["id"], q["doc"], q["question"], "| want", q["answers"][0], "| got",
                  a and (a["answer"], a["doc"], a["cells"], round(a["cover"], 2), ix["tables"][a["table"]]["id"]),
                  "| docs", [h["doc"] for h in hits[:4]])
    return good, shown


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "test"
    g, shown = run(which, "--bm25" not in sys.argv, "-v" in sys.argv)
    n = sum(map(len, g.values()))
    print(which, f"{sum(map(sum, g.values()))}/{n}", {k: f"{sum(v)}/{len(v)}" for k, v in g.items()})
    print(f"  with the not-found cut-off: {shown.count((True, True))} right, {shown.count((False, True))} wrong, "
          f"{shown.count((True, False)) + shown.count((False, False))} declined")
