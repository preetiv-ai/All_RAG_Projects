"""Write docs/data.js for the browser demo from data/index.json and data/results.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from lookup_eval import get_index  # noqa: E402

ix = get_index()
docs = sorted({c["doc"] for c in ix["chunks"]})
data = {
    "docs": docs,
    "tables": [{k: t[k] for k in ("doc", "page", "caption", "headers", "rows")} for t in ix["tables"]],
    "prose": [c for c in ix["chunks"] if "table" not in c],
    "plain": ix["plain"],
    "questions": json.loads((ROOT / "eval/questions.json").read_text()),
}
res = ROOT / "data/results.json"
data["results"] = json.loads(res.read_text()) if res.exists() else None
out = ROOT / "docs/data.js"
out.write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") + ";\n")
print(out, f"{out.stat().st_size / 1e6:.1f} MB")
