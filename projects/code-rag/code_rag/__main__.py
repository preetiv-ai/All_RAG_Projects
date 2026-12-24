"""Command line: python -m code_rag index | ask"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import answer, index
from .retriever import Retriever

DEFAULT_INDEX = Path(__file__).parent.parent / "index"


def cmd_index(args) -> None:
    meta = {"name": args.name or Path(args.repo).resolve().name, "source": args.source_url}
    chunks = index.build(args.repo, args.subdir, args.out, meta)
    links = sum(len(c.calls) for c in chunks)
    print(f"Indexed {len(chunks)} chunks and {links} call links into {args.out}")


def cmd_ask(args) -> None:
    from .embed import Embedder

    meta, chunks, vectors = index.load(args.index)
    retriever = Retriever(chunks, vectors, Embedder())
    result = retriever.search(args.question, k=args.k)

    if not result.answerable:
        if result.unknown:
            print(f"{meta['name']} has no code named {', '.join(result.unknown)}.")
        else:
            print(f"That does not look like a question about {meta['name']}'s code.")
        return

    sources = [c for c, _ in result.hits] + retriever.neighbours(result)
    if args.no_llm:
        print(answer.walkthrough(result, retriever.by_id))
    else:
        import anthropic

        try:
            text = answer.ask_claude(
                args.question, sources, lambda s: print(s, end="", flush=True)
            )
        except (anthropic.AuthenticationError, TypeError) as err:
            # With no credentials at all the SDK raises TypeError.
            sys.exit(f"Could not sign in to Claude ({err}).\nSee the README, or add --no-llm.")
        except anthropic.APIConnectionError:
            sys.exit("Could not reach the Claude API. Check your connection, or add --no-llm.")
        except anthropic.APIStatusError as err:
            sys.exit(f"Claude API error {err.status_code}: {err.message}")
        verdict = answer.check(text, sources)
        print(f"\n\nCheck: {verdict.citations} citations, {len(verdict.bad_citations)} invalid")
        if verdict.unknown_names:
            print("Names not found in the sources:", ", ".join(verdict.unknown_names))

    print("\nSources")
    for n, c in enumerate(sources, 1):
        print(f"  S{n}  {c.path}:{c.start}-{c.end}  {c.qualname}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="code_rag", description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("index", help="index a Python repository")
    p.add_argument("repo")
    p.add_argument("--subdir", default="", help="only index this folder, e.g. src/flask")
    p.add_argument("--out", default="my-index")
    p.add_argument("--name", default="")
    p.add_argument("--source-url", default="", help="e.g. https://github.com/o/r/blob/v1")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("ask", help="ask a question about the indexed code")
    p.add_argument("question")
    p.add_argument("--index", default=os.fspath(DEFAULT_INDEX))
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--no-llm", action="store_true", help="no AI model, just facts from the code")
    p.set_defaults(fn=cmd_ask)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
