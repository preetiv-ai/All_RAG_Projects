"""Copies newer versions of the projects into projects/.

    python scripts/sync_projects.py ../my-repos

The folder you name holds one folder per project, for example ../my-repos/code-rag.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = shutil.ignore_patterns(".git", ".github", ".venv", "node_modules", "__pycache__", ".pytest_cache", "*.zip", "model.safetensors")

if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit(__doc__)
    names = sorted({json.loads(p.read_text(encoding="utf-8"))["project"] for p in ROOT.glob("backends/*/manifest.json")})
    for name in names:
        source, target = Path(sys.argv[1]) / name, ROOT / "projects" / name
        if not source.is_dir():
            print(f"kept     {name} (not in that folder)")
            continue
        fresh = target.with_name(name + ".new")
        shutil.rmtree(fresh, ignore_errors=True)
        shutil.copytree(source, fresh, ignore=SKIP)
        shutil.rmtree(target, ignore_errors=True)
        fresh.rename(target)
        print(f"updated  {name}")
    print("Now run the tests: python -m pytest")
