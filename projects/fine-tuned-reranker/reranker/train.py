"""Fine-tune a cross-encoder on FiQA with BM25 hard negatives.

Each training group is one question, one accepted answer and N negatives. The loss is
a softmax over the group: the accepted answer has to outscore the negatives.
The checkpoint kept is the one with the best dev nDCG@10. The test set is never read here.

Run: python -m reranker.train   (an interrupted run picks up from its last 200-step save)
"""
import argparse
import json
import random
import time

import torch
from transformers import get_linear_schedule_with_warmup

from .data import ROOT, load
from .metrics import score_all
from .scoring import MAX_LENGTH, OFF_THE_SHELF, autocast, load_model, rerank_split


def build_groups(split, n_neg, rng, positives="all"):
    """One group per (question, accepted answer): [positive, negative, ...] doc ids.

    positives="retrieved" keeps only accepted answers that BM25 also found, so that
    positives and negatives come from the same candidate list, as they do at test time.
    """
    groups = []
    for row in split.values():
        relevant = set(row["relevant"])
        pool = [d for d in row["candidates"] if d not in relevant]
        for pos in row["relevant"]:
            if positives == "retrieved" and pos not in row["candidates"]:
                continue
            if len(pool) >= n_neg:
                groups.append((row["query"], [pos] + rng.sample(pool, n_neg)))
    rng.shuffle(groups)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=OFF_THE_SHELF)
    ap.add_argument("--out", default="model")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--negatives", type=int, default=3)
    ap.add_argument("--positives", choices=["all", "retrieved"], default="retrieved")
    ap.add_argument("--groups-per-batch", type=int, default=8)
    ap.add_argument("--evals-per-epoch", type=int, default=1)
    ap.add_argument("--max-groups", type=int, help="stop each epoch early, for a quick trial")
    ap.add_argument("--dev-depth", type=int, default=100, help="candidates per dev question while training")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    corpus, train, dev = load("corpus"), load("train"), load("dev")
    for row in train.values():  # a few accepted answers are empty and were dropped from the corpus
        row["relevant"] = [d for d in row["relevant"] if d in corpus]

    ce = load_model(args.base)
    model, tok = ce.model, ce.tokenizer
    # Attention dropout draws one random number per token pair, which takes half the
    # training time on a CPU. Hidden-state dropout stays on.
    for name, module in model.named_modules():
        if name.endswith("attention.self.dropout"):
            module.p = 0.0
    n_groups = min(len(build_groups(train, args.negatives, random.Random(0), args.positives)), args.max_groups or 10**9)
    steps_per_epoch = n_groups // args.groups_per_batch
    total = steps_per_epoch * args.epochs
    eval_every = max(1, steps_per_epoch // args.evals_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    dev_rel = {q: set(r["relevant"]) for q, r in dev.items()}

    def dev_ndcg():
        model.eval()
        rankings, _ = rerank_split(ce, dev, corpus, args.dev_depth)
        model.train()
        return float(score_all(rankings, dev_rel)["ndcg@10"].mean())

    out = ROOT / args.out
    resume = ROOT / "data" / f"resume-{out.name}.pt"
    step, running, seconds = 0, 0.0, 0.0
    if resume.exists():
        state = torch.load(resume)
        if state["args"] != vars(args):
            raise SystemExit(f"{resume} is from a run with other settings. Delete it to start again.")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["rng"])
        step, best, history, seconds = state["step"], state["best"], state["history"], state["seconds"]
        print(f"resuming at step {step}/{total}", flush=True)
    else:
        best = dev_ndcg()
        history = [{"step": 0, "dev_ndcg@10": best}]
        print(f"{n_groups} groups, {total} steps; dev nDCG@10 before training {best:.4f}", flush=True)
        ce.save_pretrained(str(out))
    start = time.time() - seconds
    model.train()
    for epoch in range(args.epochs):
        groups = build_groups(train, args.negatives, random.Random(args.seed + epoch), args.positives)  # fresh negatives each epoch
        for b in range(steps_per_epoch):
            if epoch * steps_per_epoch + b < step:
                continue  # done before the run was interrupted
            batch = groups[b * args.groups_per_batch:(b + 1) * args.groups_per_batch]
            pairs = [(q, corpus[d]) for q, docs in batch for d in docs]
            enc = tok([p[0] for p in pairs], [p[1] for p in pairs], padding=True,
                      truncation="longest_first", max_length=MAX_LENGTH, return_tensors="pt").to(model.device)
            with autocast():
                logits = model(**enc).logits
            logits = logits.float().view(len(batch), -1)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=logits.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            running += loss.item()
            if step % 50 == 0:
                print(f"step {step}/{total} loss {running / 50:.4f} {time.time() - start:.0f}s", flush=True)
                running = 0.0
            if (step % eval_every == 0 and total - step >= eval_every // 2) or step == total:
                score = dev_ndcg()
                history.append({"step": step, "dev_ndcg@10": score})
                print(f"step {step} dev nDCG@10 {score:.4f}{' (best)' if score > best else ''}", flush=True)
                if score > best:
                    best = score
                    ce.save_pretrained(str(out))
            if step % 200 == 0:
                tmp = resume.with_suffix(".tmp")
                torch.save({"args": vars(args), "model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "rng": torch.get_rng_state(), "step": step, "best": best,
                            "history": history, "seconds": time.time() - start}, tmp)
                tmp.replace(resume)
    log = {"args": vars(args), "seconds": round(time.time() - start), "best_dev_ndcg@10": best, "history": history}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"train-{out.name}.json").write_text(json.dumps(log, indent=1))
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
