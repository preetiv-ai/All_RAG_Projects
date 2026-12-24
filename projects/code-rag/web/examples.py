"""Precompute vectors for the example buttons so they work before the model downloads."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code_rag.embed import Embedder  # noqa: E402

EXAMPLES = [
    "Explain url_for",
    "What does Flask.wsgi_app do?",
    "How is the session cookie signed?",
    "How does it decide which error handler to run for an exception?",
    "How do class based views pick the function for GET or POST?",
    "What stops me from adding routes after the first request?",
]

if __name__ == "__main__":
    e = Embedder()
    vectors = {q: [round(float(x) * 127) for x in e.query(q)] for q in EXAMPLES}
    (ROOT / "index" / "examples.json").write_text(json.dumps(vectors), encoding="utf-8")
