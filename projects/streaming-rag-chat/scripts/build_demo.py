"""Write web/corpus.json, which the static demo searches. Run after changing docs/."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retriever import load_chunks  # noqa: E402

chunks = [asdict(c) for c in load_chunks(ROOT / "docs")]
(ROOT / "web" / "corpus.json").write_text(json.dumps(chunks, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {len(chunks)} passages to web/corpus.json")
