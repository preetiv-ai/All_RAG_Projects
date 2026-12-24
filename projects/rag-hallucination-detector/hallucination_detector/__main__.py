"""Command line: check an answer against text files, or ask a question and check what Claude writes."""

import argparse
import json
import re
from pathlib import Path

from . import HallucinationDetector
from .pipeline import CheckedRAG, claude_generator

MARKS = {"supported": "ok ", "no_claim": "-  ", "unsupported": "?? ", "contradicted": "XX "}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m hallucination_detector", description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="text files; blank lines separate passages")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--answer", help="the answer to check against all the passages")
    what.add_argument("--ask", metavar="QUESTION", help="retrieve, answer with Claude, then check the answer")
    parser.add_argument("--mode", choices=["full", "lexical"], default="full")
    parser.add_argument("--threshold", type=float, help="flag sentences scoring at or above this (0 to 1)")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args()

    passages = [p.strip() for f in args.files for p in re.split(r"\n\s*\n", f.read_text(encoding="utf-8")) if p.strip()]
    detector = HallucinationDetector(args.mode, args.threshold)
    if args.ask:
        report = CheckedRAG(passages, claude_generator(), detector).ask(args.ask).report
    else:
        report = detector.check(args.answer, passages)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    for s in report.sentences:
        print(f"{MARKS[s.verdict]}{s.score:.2f}  {s.text}")
        if s.flagged:
            print(f"         {s.verdict}; closest source: {s.evidence[0]['text'] if s.evidence else 'none'}")
    print(f"\n{len(report.flagged)} of {len(report.sentences)} sentences flagged.")


if __name__ == "__main__":
    main()
