"""Score the test questions with one model and save the raw scores to data/.

Run: python -m reranker.evaluate --model cross-encoder/ms-marco-MiniLM-L6-v2 --name off-the-shelf
     python -m reranker.evaluate --model model --name v2
Then: python -m reranker.report
"""
import argparse
import time

from .data import ROOT, load, save
from .scoring import MAX_LENGTH, load_model, rerank_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--limit", type=int, help="only the first N test questions")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = ap.parse_args()
    corpus, test = load("corpus"), load("test")
    if args.limit:
        test = dict(list(test.items())[:args.limit])
    local = ROOT / args.model
    model = load_model(local if local.exists() else args.model, args.max_length)
    start = time.time()
    _, scores = rerank_split(model, test, corpus, args.depth)
    seconds = time.time() - start
    save(f"scores-{args.name}", {"seconds_per_question": seconds / len(test), "depth": args.depth,
                                 "max_length": args.max_length, "scores": scores})
    print(f"{args.name}: {len(test)} questions, {seconds / len(test):.2f}s each", flush=True)


if __name__ == "__main__":
    main()
