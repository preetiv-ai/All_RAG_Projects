"""Runs without Ollama: a small stand-in turns words into vectors and returns a set answer."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kb import ask as ask_mod
from kb import ollama, vectors
from kb.config import Config
from kb.db import connect
from kb.extract import extract_all
from kb.scan import scan
from kb.server import create_app

REPO = Path(__file__).parent.parent
quiet = {"log": lambda *a: None}


def fake_embed(url, model, texts):
    out = []
    for t in texts:
        v = np.zeros(256)
        for w in re.findall(r"\w+", t.lower()):
            v[sum(map(ord, w)) % 256] += 1
        out.append(v.tolist())
    return out


@pytest.fixture
def lib(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    shutil.copytree(REPO / "sample_notes", notes)
    cfg = Config(roots=[notes], skip_dirs=set(), project_dirs=[], data_dir=tmp_path / "data")
    con = connect(cfg.db_path)
    monkeypatch.setattr(ollama, "embed", fake_embed)
    monkeypatch.setattr(ask_mod, "MIN_SIMILARITY", 0.0)
    update(con, cfg)
    return con, cfg, notes


def update(con, cfg):
    scan(con, cfg, **quiet)
    extract_all(con, cfg, **quiet)
    return vectors.embed_all(con, cfg, **quiet)["embedded"]


def paths(con, cfg, q):
    return [s["path"] for s in ask_mod.retrieve(con, cfg, q)["sources"]]


def test_pdf_answer_has_its_page(lib):
    con, cfg, _ = lib
    s = ask_mod.retrieve(con, cfg, "dishwasher error code E15")["sources"][0]
    assert (s["path"], s["locator"]) == ("home/dishwasher-warranty.pdf", "p. 3")


def test_only_changed_notes_are_embedded_again(lib):
    con, cfg, notes = lib
    assert update(con, cfg) == 0
    (notes / "food/dal.md").write_text("# Dal\n\nUse zanzibar pepper.\n")
    assert update(con, cfg) == 1
    assert paths(con, cfg, "zanzibar pepper")[0] == "food/dal.md"
    assert not con.execute("SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH 'turmeric'").fetchall()


def test_deleted_note_is_no_longer_found(lib):
    con, cfg, notes = lib
    (notes / "food/dal.md").unlink()
    update(con, cfg)
    assert "food/dal.md" not in paths(con, cfg, "red lentils ghee cumin")


def test_copy_is_read_when_its_original_goes(lib):
    con, cfg, notes = lib
    shutil.copy(notes / "food/dal.md", notes / "food/dal copy.md")
    update(con, cfg)
    assert "food/dal copy.md" not in paths(con, cfg, "red lentils ghee cumin")
    (notes / "food/dal.md").unlink()
    update(con, cfg)
    assert paths(con, cfg, "red lentils ghee cumin")[0] == "food/dal copy.md"


def test_notes_are_never_written(lib, monkeypatch):
    con, cfg, notes = lib
    state = lambda: {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in notes.rglob("*")}
    before = state()
    monkeypatch.setattr(ollama, "chat", lambda *a: iter(["ok [1]"]))
    update(con, cfg)
    list(ask_mod.ask(con, cfg, "tyres"))
    assert state() == before


def test_embedding_continues_after_a_stop(lib, monkeypatch):
    con, cfg, _ = lib
    total = con.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0]
    con.execute("DELETE FROM chunk_vectors")
    calls = []

    def fails_second_time(*a):
        calls.append(1)
        if len(calls) == 2:
            raise ollama.OllamaError("stopped")
        return fake_embed(*a)

    monkeypatch.setattr(ollama, "embed", fails_second_time)
    with pytest.raises(ollama.OllamaError):
        vectors.embed_all(con, cfg, **quiet)
    monkeypatch.setattr(ollama, "embed", fake_embed)
    assert vectors.embed_all(con, cfg, **quiet)["embedded"] == total - vectors.BATCH


def test_without_ollama_you_still_get_passages(lib, monkeypatch):
    con, cfg, _ = lib
    monkeypatch.undo()
    cfg.ollama_url = "http://127.0.0.1:9"
    events = list(ask_mod.ask(con, cfg, "Corolla tyres"))
    assert events[0]["sources"][0]["path"] == "home/car-corolla.md"
    assert "cannot reach Ollama" in " ".join(e.get("text", "") for e in events)
    assert events[-1]["answered"] is False


@pytest.mark.parametrize("q", ["", "???", '"', "what is it", "AND OR NOT (", "ā 你好"])
def test_odd_questions_do_not_crash(lib, q):
    con, cfg, _ = lib
    ask_mod.retrieve(con, cfg, q)


SRC = [{"n": 1, "path": "a.md", "locator": "§ x", "text": "It costs $14,500 from 9 May 2026."},
       {"n": 2, "path": "b.pdf", "locator": "p. 4", "text": "Nothing here for ten years."}]


@pytest.mark.parametrize("answer, warning", [
    ("It costs $14,500. [1]", None),
    ("It is dear. It costs $14,500 [1].", None),
    ("It lasts 10 years [2].", None),
    ("It costs $15,400 [1].", "15,400 is not in"),
    ("It costs $14,500 [2].", "14,500 is not in"),
    ("It costs $14,500.", "No source given"),
    ("It costs $14,500 [7].", "does not exist"),
    ("Yes [1]. It is also blue.", "No source given: It is also blue."),
])
def test_answer_check(answer, warning):
    found = ask_mod.check(answer, SRC)["warnings"]
    assert (not found) if warning is None else (len(found) == 1 and warning in found[0])


def test_server(lib, monkeypatch):
    con, cfg, _ = lib
    monkeypatch.setattr(ollama, "chat", lambda *a: iter(["33 psi", " [1]"]))
    web = TestClient(create_app(cfg), base_url="http://127.0.0.1")
    events = [json.loads(x) for x in web.post("/api/ask", json={"question": "Corolla tyres"}).text.splitlines()]
    assert [e["type"] for e in events] == ["sources", "text", "text", "done"]
    assert web.get("/api/status").json()["files"] == 25
    assert web.get("/").status_code == web.get("/web/app.js").status_code == 200
    for private in ("/config.toml", "/data/catalog.db", "/web/../data/catalog.db", "/web/%2e%2e/config.example.toml"):
        assert web.get(private).status_code == 404
    assert web.get("/api/status", headers={"Host": "evil.example"}).status_code == 400


def test_page_lists_every_sample_note():
    listed = set(re.findall(r'^  "(.+\.\w+)",$', (REPO / "web/samples.js").read_text(encoding="utf-8"), re.M))
    assert listed == {p.relative_to(REPO / "sample_notes").as_posix()
                      for p in (REPO / "sample_notes").rglob("*") if p.is_file()}


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_browser_code():
    r = subprocess.run(["node", "--test", str(REPO / "tests/brain.test.mjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_running_page_sees_an_edit_to_the_newest_note(lib):
    """The newest passage's id is reused after an edit, which must not leave an old vector in memory."""
    con, cfg, notes = lib
    last = con.execute("SELECT f.rel_path FROM files f JOIN chunks c ON c.file_id=f.id ORDER BY c.id DESC").fetchone()[0]
    (notes / last).write_text("# A\n\nfirst words\n")
    update(con, cfg)
    vectors.search(con, cfg, "x")
    (notes / last).write_text("# A\n\nzebra crossing\n")
    update(con, cfg)
    want = vectors._unit(fake_embed("", "", ["zebra crossing"]))[0]
    ids, mat = vectors._matrix(con, cfg)
    newest = np.frombuffer(con.execute("SELECT vec FROM chunk_vectors WHERE chunk_id=?", (int(ids[-1]),)).fetchone()[0], np.float16)
    assert np.allclose(mat[-1], newest) and mat[-1] @ want > 0.3


def test_date_in_the_main_title_reaches_every_section(lib):
    con, cfg, _ = lib
    s = ask_mod.retrieve(con, cfg, "search outage config change pool")["sources"][0]
    assert s["locator"].startswith("§ Search outage, 21 May 2026 › ")
