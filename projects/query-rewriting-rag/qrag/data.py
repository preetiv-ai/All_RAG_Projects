"""Download and load IBM's MTRAG benchmark (real multi-turn conversations with labelled passages)."""
import io
import json
import os
import zipfile
import zlib
from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/IBM/mt-rag-benchmark/main"
DATA = Path(os.environ.get("QRAG_DATA", Path(__file__).resolve().parents[1] / "data"))
DOMAINS = {
    "clapnq": "Wikipedia",
    "cloud": "IBM Cloud docs",
    "fiqa": "Personal finance",
    "govt": "US government sites",
}


def _fetch(remote: str, local: Path) -> Path:
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {remote}")
        r = requests.get(f"{BASE}/{remote}", timeout=300)
        r.raise_for_status()
        # Write to a temporary name so an interrupted download is never mistaken for a complete one.
        tmp = local.with_name(local.name + ".part")
        tmp.write_bytes(r.content)
        tmp.rename(local)
    return local


def _jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(domain: str) -> list[dict]:
    """Every passage in one domain, as {id, title, text, url}."""
    z = _fetch(f"corpora/passage_level/{domain}.jsonl.zip", DATA / f"{domain}.jsonl.zip")
    out = []
    with zipfile.ZipFile(z) as archive:
        with archive.open(f"{domain}.jsonl") as f:
            for line in io.TextIOWrapper(f, encoding="utf-8"):
                p = json.loads(line)
                out.append({"id": p["_id"], "title": p.get("title") or "",
                            "text": p["text"], "url": p.get("url") or ""})
    return out


def split_of(conversation_id: str) -> str:
    """Put a quarter of conversations in dev. All turns of a conversation stay on the same side."""
    return "dev" if zlib.crc32(conversation_id.encode()) % 4 == 0 else "test"


def load_questions(domain: str) -> list[dict]:
    """Questions with their history, the human-written rewrite and the relevant passage ids."""
    root = "mtrag-human/retrieval_tasks"

    def queries(kind):
        path = _fetch(f"{root}/{domain}/{domain}_{kind}.jsonl", DATA / f"{domain}_{kind}.jsonl")
        return {q["_id"]: q["text"] for q in _jsonl(path)}

    last, human = queries("lastturn"), queries("rewrite")
    relevant: dict[str, set] = {}
    qrels = _fetch(f"{root}/{domain}/qrels/dev.tsv", DATA / f"{domain}_qrels.tsv")
    for row in qrels.read_text(encoding="utf-8").splitlines()[1:]:
        qid, pid, score = row.split("\t")
        if int(score) > 0:
            relevant.setdefault(qid, set()).add(pid)

    tasks = _fetch("mtrag-human/generation_tasks/reference.jsonl", DATA / "reference.jsonl")
    history = {t["task_id"]: t["input"][:-1] for t in _jsonl(tasks)}

    clean = lambda s: s.replace("|user|:", "").strip()
    out = []
    for qid, text in last.items():
        conv, turn = qid.split("<::>")
        out.append({
            "id": qid, "domain": domain, "turn": int(turn), "split": split_of(conv),
            "history": [{"role": "user" if m["speaker"] == "user" else "assistant",
                         "content": m["text"]} for m in history[qid]],
            "question": clean(text), "human": clean(human[qid]),
            "relevant": sorted(relevant[qid]),
        })
    return out
