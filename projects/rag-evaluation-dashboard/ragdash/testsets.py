"""The six test sets. Each reads the documents and questions of a neighbouring project.

A question's `gold` is a list of needs. A need is a list of passage numbers, any one of which
satisfies it. Most questions have one need. A multi-hop question has one per fact.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

PROJECTS = Path(__file__).resolve().parents[2]


@dataclass
class TestSet:
    id: str
    name: str
    about: str
    passages: list[dict]   # {"title", "text"}
    questions: list[dict]  # {"id", "question", "answer", "kind", "gold"}


def _read(path):
    return json.loads((PROJECTS / path).read_text(encoding="utf-8"))


def _squash(text):
    return re.sub(r"\s+", " ", text)


def code():
    chunks = _read("code-rag/index/chunks.json")["chunks"]
    where = {c["id"]: i for i, c in enumerate(chunks)}
    data = _read("code-rag/eval/questions.json")
    rows = [(kind, q, gold) for split in ("dev", "test") for kind, q, gold in data[split]]
    return TestSet(
        "code", "Flask source code", "Find the function that does something, by name or by description.",
        [{"title": c["id"].removeprefix("src/flask/").replace("::", " · "), "text": c["code"]} for c in chunks],
        [{"id": f"code-{n}", "question": q, "answer": "", "kind": "Names the code" if kind == "named" else "Describes it",
          "gold": [[where["src/flask/" + g] for g in gold]]} for n, (kind, q, gold) in enumerate(rows, 1)])


def visas():
    chunks = _read("nz-immigration-faq-bot/docs/data/index.json")["chunks"]
    rows = [r for r in _read("nz-immigration-faq-bot/eval/questions.json") if r["want"]]
    return TestSet(
        "visas", "NZ visa law", "Everyday visa questions, answered by the Immigration Act and Regulations.",
        [{"title": f"{c['title']}, {c['heading']}", "text": c["text"]} for c in chunks],
        [{"id": f"visas-{n}", "question": r["q"], "answer": "", "kind": "One passage",
          "gold": [[i for i, c in enumerate(chunks) if c["heading"].startswith(tuple(r["want"]))]]} for n, r in enumerate(rows, 1)])


def holidays():
    import sys
    sys.path.insert(0, str(PROJECTS / "long-context-vs-rag"))
    from benchmark.document import chunk_corpus
    chunks = chunk_corpus("two_acts")
    texts = [_squash(c.text) for c in chunks]
    questions = []
    for r in _read("long-context-vs-rag/data/questions.json"):
        if r["evidence"]:
            gold = [[i for i, t in enumerate(texts) if chunks[i].act == "Holidays Act 2003" and _squash(e) in t] for e in r["evidence"]]
            questions.append({"id": f"holidays-{r['id']}", "question": r["question"], "answer": r["answer"],
                              "kind": "One passage" if len(gold) == 1 else "Several passages", "gold": gold})
    split = [c.text.split("]\n", 1) for c in chunks]
    return TestSet("holidays", "NZ holidays law", "Leave and public holiday rules, with a similar-sounding Act mixed in.",
                   [{"title": head.lstrip("["), "text": body} for head, body in split], questions)


def notes():
    import pdfplumber
    folder, passages, where = PROJECTS / "personal-second-brain/sample_notes", [], {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        if path.suffix == ".pdf":
            with pdfplumber.open(path) as pdf:
                parts = [(f"p. {n}", page.extract_text()) for n, page in enumerate(pdf.pages, 1)]
        elif path.suffix == ".md":
            parts = [tuple(s.split("\n", 1)) for s in re.split(r"^#+ ", path.read_text(encoding="utf-8"), flags=re.M) if s.strip()]
        else:
            parts = [("part 1", path.read_text(encoding="utf-8"))]
        for part in parts:
            if len(part) == 2 and part[1].strip():
                where[name, part[0].strip()] = len(passages)
                passages.append({"title": f"{name}, {part[0].strip()}", "text": part[1].strip()})
    data = _read("personal-second-brain/eval/questions.json")
    rows = [r for r in data["tune"] + data["test"] if r["source"]]
    return TestSet("notes", "Personal notes", "Short questions about a small folder of made-up notes and two PDFs.", passages,
                   [{"id": f"notes-{n}", "question": r["q"], "answer": "; ".join(a.replace("|", " or ") for a in r["answer"]),
                     "kind": "One passage", "gold": [[where[tuple(r["source"])]]]} for n, r in enumerate(rows, 1)])


def kubernetes():
    chunks = _read("multi-hop-graph-rag/data/chunks.json")["chunks"]
    return TestSet(
        "kubernetes", "Kubernetes docs", "Many questions need two facts from two different pages.",
        [{"title": f"{c['title']}, {c['heading']}", "text": c["text"]} for c in chunks],
        [{"id": f"kubernetes-{r['id']}", "question": r["question"], "answer": r["answer_contains"].replace("|", " or "),
          "kind": "One passage" if len(r["hops"]) == 1 else "Several passages",
          "gold": [[i for i, c in enumerate(chunks) if re.search(h["evidence"], c["text"], re.S)] for h in r["hops"]]}
         for r in _read("multi-hop-graph-rag/eval/questions.json")])


def wikipedia():
    passages = _read("multi-hop-graph-rag/data/multihop/corpus.json")
    where = {p["id"]: i for i, p in enumerate(passages)}
    return TestSet(
        "wikipedia", "Wikipedia chains", "MuSiQue questions that need two to four facts, each leading to the next.",
        [{"title": p["title"], "text": p["text"]} for p in passages],
        [{"id": f"wikipedia-{n}", "question": r["question"], "answer": " or ".join(r["answers"]), "kind": "Several passages",
          "gold": [[where[s["passage"]]] for s in r["gold_steps"]]}
         for n, r in enumerate(_read("multi-hop-graph-rag/data/multihop/questions.json"), 1)])


BUILDERS = (code, visas, holidays, notes, kubernetes, wikipedia)


def load_all():
    sets = [build() for build in BUILDERS]
    for s in sets:
        for q in s.questions:
            if not q["gold"] or not all(q["gold"]):
                raise ValueError(f"{q['id']} has no passage that answers it")
    return sets
