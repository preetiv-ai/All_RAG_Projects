# Fine-tuned reranker

A reranker takes the results of a fast search and puts the best ones first. This project fine-tunes a small one (MiniLM cross-encoder, 22M parameters) on personal finance questions and compares it with the same model off the shelf.

Fine-tuning helped, but only after a mistake in the training data was fixed. The first attempt was no better than the off-the-shelf model.

Open `index.html` to compare the rankings on 100 random test questions. It works from disk or on GitHub Pages.

## Results

648 test questions from FiQA. BM25 keyword search picks 100 candidates per question and each model reorders them.

| System | nDCG@10 | MRR@10 | Hit@1 | Hit@5 |
|---|---|---|---|---|
| BM25 only | 0.238 | 0.299 | 0.225 | 0.397 |
| Off-the-shelf reranker | 0.344 | 0.417 | 0.321 | 0.546 |
| Fine-tuned v1 (all accepted answers) | 0.334 | 0.410 | 0.329 | 0.518 |
| **Fine-tuned v2 (retrieved answers only)** | **0.369** | **0.446** | **0.356** | **0.565** |
| Best possible with these candidates | 0.588 | 0.750 | 0.750 | 0.750 |

Change in nDCG@10 against the off-the-shelf model, with a 95% paired bootstrap interval:

- v1: -0.010 (-0.023 to +0.004), so no reliable difference
- v2: +0.025 (+0.016 to +0.035). It ranked better on 154 questions, the same on 408 and worse on 86.

The Hit@5 gain for v2 (+0.019) is not reliable on its own: its interval is -0.002 to +0.040.

## What went wrong in v1

Each training example is a question, one accepted answer and three wrong answers. The wrong answers always came from BM25's top 100. The accepted answers came from the labels, and BM25 had missed 54% of them. So "matches the question's keywords poorly" became a clue that an answer was right.

It showed up at test time. 38% of v1's top-5 picks came from BM25 ranks 51 to 100, against 16% for the off-the-shelf model, and only 4% of those picks were accepted answers.

v2 trains only on accepted answers that BM25 also found, so right and wrong answers come from the same list, as they do in use. That leaves 6,467 training groups instead of 14,131. It beat v1 with less than half the data.

v1 was also checked on the development questions with only 20 candidates each, where it looked better than the off-the-shelf model. The harm appeared only with 100 candidates. v2 was checked with 100.

## Read the numbers with these in mind

- The v2 fix was chosen after seeing v1's test results. v2 also improved on the separate development questions (0.342 to 0.362), but the test set was not untouched when v2 was designed.
- Each version was trained once, with one random seed. The intervals cover the choice of questions, not the luck of a training run.
- Two settings differ between v1 and v2: the training answers, and how the checkpoint was picked. Both runs ended up keeping their final step, so the training answers are the likely cause.
- All models read the first 256 tokens of a question and answer. On 200 questions with 50 candidates, giving the off-the-shelf model 512 tokens raised it from 0.352 to 0.364. v2 at 256 tokens scored 0.384 there.
- FiQA has few labels per question, so some answers counted as wrong are good answers that nobody labelled.
- BM25 finds no accepted answer at all for 25% of questions. A better first search would raise the ceiling for every reranker.

## Try it

```
pip install -r requirements.txt
python -m reranker.data                # downloads FiQA, about 30 seconds
python -m reranker.ask "Should I pay off my mortgage early or invest?"
```

If the download fails on a network that blocks Hugging Face's Xet servers, set `HF_HUB_DISABLE_XET=1`.

## Reproduce

```
python -m reranker.train                                   # v2, saved to model/
python -m reranker.train --positives all --dev-depth 20 --evals-per-epoch 2 --out model-v1
python -m reranker.evaluate --model cross-encoder/ms-marco-MiniLM-L6-v2 --name off-the-shelf
python -m reranker.evaluate --model model-v1 --name v1
python -m reranker.evaluate --model model --name v2
python -m reranker.report              # results/ and demo-data.js
pytest
```

On a 4-core CPU without a GPU, training v2 took about 30 minutes plus the development checks, and each test evaluation about 20 minutes. Training saves its progress every 200 steps and resumes if interrupted.

| File | What it does |
|---|---|
| `reranker/data.py` | Loads FiQA and builds BM25 candidates |
| `reranker/train.py` | Fine-tunes with a softmax loss over one right and three wrong answers |
| `reranker/evaluate.py`, `report.py` | Scores the test set, then builds the tables and demo data |
| `reranker/metrics.py` | nDCG, MRR, Hit and the bootstrap |
| `model/` | v2 weights, 45 MB in half precision |

## Sources

- Data: [FiQA from BEIR](https://huggingface.co/datasets/BeIR/fiqa), CC BY-SA 4.0. `demo-data.js` contains shortened excerpts under the same licence. These are public forum posts, not financial advice.
- Base model: [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), Apache 2.0.
