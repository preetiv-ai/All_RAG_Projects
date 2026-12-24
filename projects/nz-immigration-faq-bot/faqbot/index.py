"""Build the ChromaDB index, and export the same index for the web page."""
import base64
import json
from pathlib import Path

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from .chunk import chunk_pages, search_text

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "chroma"
WEB = ROOT / "docs" / "data" / "index.json"
NAME = "inz_pages"


def main():
    pages = [json.loads(l) for l in (ROOT / "data" / "pages.jsonl").read_text().splitlines()]
    chunks = chunk_pages(pages)
    embed = DefaultEmbeddingFunction()  # all-MiniLM-L6-v2, 384 dimensions, unit length
    vecs = []
    for i in range(0, len(chunks), 64):
        vecs.extend(embed([search_text(c) for c in chunks[i : i + 64]]))
    vecs = np.asarray(vecs, dtype=np.float32)

    client = chromadb.PersistentClient(str(DB))
    if NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(NAME)
    col = client.create_collection(NAME, embedding_function=embed, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 500):
        part = chunks[i : i + 500]
        col.add(
            ids=[str(c["id"]) for c in part],
            embeddings=vecs[i : i + 500],
            documents=[c["text"] for c in part],
            metadatas=[{k: c[k] for k in ("url", "title", "heading", "fetched")} for c in part],
        )

    # One byte per dimension keeps the download small; ranking is nearly unchanged.
    q = np.clip(np.round(vecs * 127), -127, 127).astype(np.int8)
    WEB.parent.mkdir(parents=True, exist_ok=True)
    WEB.write_text(json.dumps({
        "built": max(p["fetched"] for p in pages),
        "pages": len(pages),
        "dim": int(vecs.shape[1]),
        "chunks": chunks,
        "vectors": base64.b64encode(q.tobytes()).decode(),
    }, ensure_ascii=False))
    print(f"{len(pages)} pages, {len(chunks)} passages, {WEB.stat().st_size / 1e6:.1f} MB for the web page")


if __name__ == "__main__":
    main()
