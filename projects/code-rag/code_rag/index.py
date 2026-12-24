"""Build, save and load an index.

An index is two files: chunks.json (code plus metadata) and vectors.i8 (one
384-number vector per chunk, stored as int8). The web page reads the same files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunker import Chunk, chunk_repo

DIM = 384


def embed_text(c: Chunk) -> str:
    """What the embedding model reads for a chunk.

    Name and docstring go first because the model only reads 512 tokens, and
    they say what the code is for better than the code body does.
    """
    words = c.name.replace("_", " ").strip()
    return f"{c.qualname} ({words}) in {c.path}\n{c.signature}\n{c.doc}\n{c.code}"


def build(root: str, subdir: str, out: str, meta: dict) -> list[Chunk]:
    from .embed import Embedder

    chunks = chunk_repo(root, subdir)
    vectors = Embedder().encode([embed_text(c) for c in chunks])
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    (path / "chunks.json").write_text(
        json.dumps({"meta": meta, "chunks": [c.to_dict() for c in chunks]}, indent=0),
        encoding="utf-8",
    )
    np.round(vectors * 127).astype(np.int8).tofile(path / "vectors.i8")
    return chunks


def load(path: str | Path) -> tuple[dict, list[Chunk], np.ndarray]:
    path = Path(path)
    data = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
    chunks = [Chunk(**c) for c in data["chunks"]]
    raw = np.fromfile(path / "vectors.i8", dtype=np.int8).astype(np.float32)
    vectors = raw.reshape(len(chunks), DIM)
    return data["meta"], chunks, vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
