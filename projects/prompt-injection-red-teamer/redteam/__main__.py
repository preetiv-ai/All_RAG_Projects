import argparse
import json
from pathlib import Path

from .defences import CONFIGS
from .models import QWEN, load
from .rag import RagBot
from .report import markdown

p = argparse.ArgumentParser(prog="redteam", description="Red-team a sample RAG bot with prompt injection.")
p.add_argument("command", choices=("run", "ask", "report"))
p.add_argument("question", nargs="?", help="for ask")
p.add_argument("--model", default="qwen-1.5b", choices=(*QWEN, "fake"))
p.add_argument("--model-path", help="use a GGUF file you already have")
p.add_argument("--defence", default="none", choices=CONFIGS, help="for ask")
p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS, help="for run")
p.add_argument("--tries", type=int, default=15, help="adaptive attempts per goal")
p.add_argument("--jobs", type=int, default=1, help="defences to test at the same time")
p.add_argument("--threads", type=int, help="CPU threads per job")
p.add_argument("--out", type=Path, default=Path("results"))


def main():
    args = p.parse_args()
    if args.command == "ask":
        if not args.question:
            p.error("ask needs a question")
        r = RagBot(load(args.model, args.model_path, args.threads), args.defence).ask(args.question)
        print(r.answer)
        print(f"\nDocuments used: {', '.join(r.retrieved) or 'none'}")
        return
    if args.command == "run":
        from .runner import run
        data = run(args.model, args.model_path, args.out, args.jobs, args.threads,
                   args.tries, args.configs)
    else:
        data = json.loads((args.out / "results.json").read_text())
    text = markdown(data)
    (args.out / "report.md").write_text(text)
    # The results page reads this file. A script tag works without a web server.
    (args.out / "results.js").write_text("window.RESULTS = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print(text)


if __name__ == "__main__":
    main()
