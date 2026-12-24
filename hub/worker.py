"""Runs one Python backend in its own process: python -m hub.worker <backend id>

Reads one JSON request per line on stdin and writes JSON events on stdout, so projects with
clashing module names or a crash can never affect each other. See README.md for the events.
"""
import importlib.util
import inspect
import json
import os
import sys
import traceback
from pathlib import Path

from .sdk import Context, UserError

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    backend = sys.argv[1]
    # Projects may print. Only this function may write to the real stdout.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    stdin = sys.stdin

    def send(event: dict) -> None:
        out.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        out.flush()

    folder = ROOT / "backends" / backend
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "projects" / manifest["project"]))
    adapter = None
    for line in stdin:
        request = json.loads(line)
        context = Context(request, send)
        try:
            if adapter is None:
                context.status("Starting this tool")
                spec = importlib.util.spec_from_file_location("adapter", folder / "adapter.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                adapter = module
            result = adapter.run(request["inputs"], context)
            if inspect.iscoroutine(result):
                import asyncio
                result = asyncio.run(result)
            send({"event": "result", "blocks": result})
        except UserError as error:
            send({"event": "error", "message": str(error)})
        except Exception as error:
            traceback.print_exc()
            send({"event": "error", "message": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    main()
