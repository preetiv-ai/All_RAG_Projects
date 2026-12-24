"""Search by meaning: one vector per passage, kept in the same SQLite file.

Comparing a question with every vector is one matrix product. That is fast
enough for about 100,000 passages, so no separate vector database is needed.
"""
from __future__ import annotations

import time

import numpy as np

from . import ollama
from .config import Config

BATCH = 32
# File listings and raw data rows have no meaning to embed. Keyword search still covers them.
SKIP_KINDS = ("archive", "data", "dataset")

_PENDING = f"""FROM chunks c JOIN files f ON f.id = c.file_id
    LEFT JOIN chunk_vectors v ON v.chunk_id = c.id AND v.model = ?
    WHERE v.chunk_id IS NULL AND c.locator != 'name' AND f.status != 'gone'
      AND f.primary_id IS NULL AND f.kind NOT IN {SKIP_KINDS}"""


def _prefixes(model: str) -> tuple[str, str]:
    """nomic models are trained with these words in front of each text."""
    return ("search_document: ", "search_query: ") if model.startswith("nomic") else ("", "")


def _unit(vectors) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def pending(con, cfg: Config) -> int:
    return con.execute(f"SELECT COUNT(*) {_PENDING}", (cfg.embed_model,)).fetchone()[0]


def embed_all(con, cfg: Config, log=print) -> dict:
    """Embed passages that have no vector yet. Safe to stop and run again."""
    total, done, t0 = pending(con, cfg), 0, time.time()
    prefix = _prefixes(cfg.embed_model)[0]
    ids = [r[0] for r in con.execute(f"SELECT c.id {_PENDING}", (cfg.embed_model,))]
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        rows = con.execute(
            f"""SELECT c.id, f.title, c.locator, c.text FROM chunks c JOIN files f ON f.id = c.file_id
                WHERE c.id IN ({','.join('?' * len(batch))})""", batch).fetchall()
        texts = [f"{prefix}{r['title']} › {r['locator']}\n{r['text']}" for r in rows]
        vecs = _unit(ollama.embed(cfg.ollama_url, cfg.embed_model, texts)).astype(np.float16)
        con.executemany("INSERT OR REPLACE INTO chunk_vectors(chunk_id, model, vec) VALUES (?,?,?)",
                        [(r["id"], cfg.embed_model, v.tobytes()) for r, v in zip(rows, vecs)])
        # SQLite can reuse the id of a deleted passage, so ids alone do not show that a vector changed.
        con.execute("INSERT INTO meta VALUES ('vectors_version', '1') "
                    "ON CONFLICT(key) DO UPDATE SET value = value + 1")
        con.commit()
        done += len(rows)
        if start // BATCH % 20 == 19:
            rate = done / (time.time() - t0)
            log(f"  {done:,}/{total:,} passages, about {(total - done) / rate / 60:.0f} min left")
    return {"embedded": done}


_cache: dict = {}


def _matrix(con, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """All current vectors. Kept in memory until the catalog changes."""
    where = """FROM chunk_vectors v JOIN chunks c ON c.id = v.chunk_id JOIN files f ON f.id = c.file_id
               WHERE v.model = ? AND f.status != 'gone' AND f.primary_id IS NULL"""
    db = con.execute("PRAGMA database_list").fetchone()["file"]
    version = con.execute("SELECT value FROM meta WHERE key='vectors_version'").fetchone()
    key = (db, cfg.embed_model, version and version[0], *con.execute(
        f"SELECT COUNT(*), COALESCE(MAX(v.chunk_id),0), COALESCE(SUM(v.chunk_id),0) {where}",
        (cfg.embed_model,)).fetchone())
    if _cache.get("key") != key:
        rows = con.execute(f"SELECT v.chunk_id, v.vec {where} ORDER BY v.chunk_id", (cfg.embed_model,)).fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).astype(np.float32)
        _cache.update(key=key, value=(ids, mat.reshape(len(ids), -1) if len(ids) else mat))
    return _cache["value"]


def search(con, cfg: Config, question: str, limit: int = 50, also=()) -> list[tuple[int, float]]:
    """(passage id, cosine similarity), closest first, then those listed in `also`."""
    ids, mat = _matrix(con, cfg)
    if not len(ids):
        return []
    prefix = _prefixes(cfg.embed_model)[1]
    q = _unit(ollama.embed(cfg.ollama_url, cfg.embed_model, [prefix + question]))[0]
    scores = mat @ q
    top = np.argsort(-scores, kind="stable")[:limit]
    extra = np.setdiff1d(np.flatnonzero(np.isin(ids, list(also))), top)
    return [(int(ids[i]), float(scores[i])) for i in (*top, *extra)]
