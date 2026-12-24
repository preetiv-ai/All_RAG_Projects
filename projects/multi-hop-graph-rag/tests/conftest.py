import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graphrag.evaluate import load_all  # noqa: E402
from graphrag.retrieve import GraphRetriever  # noqa: E402


@pytest.fixture(scope="session")
def loaded():
    return load_all(dense=False)


@pytest.fixture(scope="session")
def retriever(loaded):
    chunks, graph, linker, bm25, _ = loaded
    return GraphRetriever(bm25, graph, linker, bm25)
