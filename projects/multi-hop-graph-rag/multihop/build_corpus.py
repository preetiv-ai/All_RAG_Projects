"""Sample MuSiQue questions and pool their paragraphs into one shared corpus.

    python -m multihop.build_corpus path/to/musique_ans_v1.0_dev.jsonl

Every question in MuSiQue ships with 20 paragraphs. Searching only those 20 would be
easy, so all paragraphs from all sampled questions go into a single corpus.
"""

import json
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "multihop"
SIZES = {"dev": {2: 12, 3: 7, 4: 5}, "test": {2: 20, 3: 12, 4: 8}, "spare": {2: 30, 3: 18, 4: 12}}


def main(source: str) -> None:
    rows = [json.loads(line) for line in open(source, encoding="utf-8")]
    random.Random(26).shuffle(rows)
    by_hops: dict[int, list] = {2: [], 3: [], 4: []}
    for row in rows:
        by_hops[int(row["id"][0])].append(row)

    passages: dict[tuple, int] = {}
    questions = []
    for split, sizes in SIZES.items():
        for hops, count in sizes.items():
            for row in [by_hops[hops].pop() for _ in range(count)]:
                ids = {}
                for p in row["paragraphs"]:
                    key = (p["title"], p["paragraph_text"])
                    ids[p["idx"]] = passages.setdefault(key, len(passages))
                questions.append({
                    "id": row["id"], "split": split, "hops": hops,
                    "question": row["question"],
                    "answers": [row["answer"], *row["answer_aliases"]],
                    "gold_steps": [
                        {"question": s["question"], "answer": s["answer"],
                         "passage": ids[s["paragraph_support_idx"]]}
                        for s in row["question_decomposition"]
                    ],
                })

    DATA.mkdir(parents=True, exist_ok=True)
    corpus = [{"id": i, "title": t, "text": x} for (t, x), i in passages.items()]
    (DATA / "corpus.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=0), encoding="utf-8")
    (DATA / "questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(corpus)} passages, {len(questions)} questions")


if __name__ == "__main__":
    main(sys.argv[1])
