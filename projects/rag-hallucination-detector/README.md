# RAG hallucination detector

Give it an answer and the passages the answer was meant to come from. It flags the sentences those passages don't support, and shows the closest source text for each one. It works after any RAG system, whichever model wrote the answer.

Everything runs on your own computer. Checking an answer needs no API key.

## Try it

**In the browser.** In the repository settings, open Pages and publish the `main` branch from the root folder. The four examples show straight away. The first time you press "Check answer", the page downloads an 87 MB model. To run the page locally, use `python -m http.server` and open http://localhost:8000.

**In the terminal.** This needs Python 3.10 or later:

```bash
pip install -r requirements.txt
python -m hallucination_detector examples/community_hall.txt \
  --answer "The hall seats 120 people. Free parking for 60 cars is available."
```

```
ok 0.00  The hall seats 120 people.
?? 0.80  Free parking for 60 cars is available.
         unsupported; closest source: The Tui Valley community hall can be booked online or at the library front desk.

1 of 2 sentences flagged.
```

**In your own RAG code:**

```python
from hallucination_detector import HallucinationDetector

detector = HallucinationDetector()
report = detector.check(answer, passages)   # passages is a list of strings
report.has_hallucination                    # True if any sentence is flagged
report.flagged                              # the sentences, with scores and closest evidence
report.supported_answer()                   # the answer with flagged sentences removed
```

**As a full pipeline.** `CheckedRAG` in `hallucination_detector/pipeline.py` retrieves passages, writes an answer with Claude and checks it:

```bash
pip install "anthropic>=1"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m hallucination_detector examples/community_hall.txt --ask "How do I book the hall?"
```

The Claude step has not been run against the live API yet. The tests use a stand-in for it.

## How it works

1. **Split** the answer into sentences.
2. **Find evidence:** for each sentence, pick the three passage sentences that share the most wording with it.
3. **Check the wording:** measure how many of the sentence's words, word pairs, numbers and names appear in no passage.
4. **Check the meaning:** a small natural-language inference (NLI) model reads the evidence and the sentence. It judges whether the evidence *entails* the sentence, *contradicts* it, or does neither.
5. **Combine** these signals with logistic regression into one score from 0 to 1, and flag scores of 0.28 or higher. A number that is in no passage is also flagged, unless the model says the evidence entails the sentence.

Sentences such as "Unable to answer from the passages" make no claim, so they are skipped.

## How accurate it is

The test uses the question-answering part of [RAGTruth](https://github.com/ParticleMedia/RAGTruth): 900 answers written by six AI models, with hallucinations marked by people. Those answers played no part in fitting the weights or the cut-off.

**Finding the bad sentences** (364 of 5,722 were bad)

| Method | Precision | Recall | F1 | 95% range for F1 |
|---|---|---|---|---|
| LettuceDetect base (reference) | 60.8% | 69.5% | 64.9% | 55.6% to 71.6% |
| **This detector** | 32.8% | 57.1% | 41.7% | 34.9% to 47.8% |
| Word check only | 31.8% | 54.9% | 40.3% | 33.2% to 46.7% |
| NLI model only | 17.5% | 51.1% | 26.1% | 21.5% to 30.5% |
| Flag everything | 6.4% | 100.0% | 12.0% | 9.0% to 15.8% |

**Finding the bad answers** (160 of 900 had at least one bad sentence)

| Method | Precision | Recall | F1 | 95% range for F1 |
|---|---|---|---|---|
| LettuceDetect base (reference) | 59.4% | 71.2% | 64.8% | 56.9% to 71.4% |
| **This detector** | 39.0% | 80.6% | 52.5% | 46.2% to 58.3% |
| Word check only | 37.9% | 75.0% | 50.3% | 44.0% to 56.2% |
| NLI model only | 27.5% | 85.0% | 41.6% | 35.9% to 46.6% |
| Flag everything | 17.8% | 100.0% | 30.2% | 25.8% to 34.1% |

Precision is the share of flags that were right. Recall is the share of real hallucinations that were caught. The range shows how much F1 could move with a different sample of questions.

For comparison, the [RAGTruth paper](https://arxiv.org/abs/2401.00396) reports these F1 scores for finding bad answers on the same test set: 45.6% when prompting GPT-4-turbo and 68.2% for a fine-tuned Llama-2-13B. Those models are from 2023.

What this means in practice:

- **Use flags to decide what a person should look at.** About two in three flagged sentences are fine, so don't delete them automatically where that matters.
- **The word check does most of the work.** The AI model adds only a little, and the ranges overlap. It does let the detector label a sentence as contradicted.
- **A model trained for this job is clearly better.** [LettuceDetect base](https://huggingface.co/KRLabsOrg/lettucedect-base-modernbert-en-v1) is a larger model trained on RAGTruth's own training answers. It scores 64.9% on sentences against 41.7% here. Training a small model on those answers is the best next step for this project.

## What it misses

- **Reversed facts in familiar words.** "The hall is open on public holidays" passes even though the passage says closed. The model does spot this contradiction, but when a sentence's words all matched the passages, its contradiction alarms were right only about 5% of the time in the training data, so they count for little.
- **True facts from outside the passages** are flagged too. It checks support, not truth.
- **Long or heavily reworded sentences** raise more false alarms.
- It is for **English** only, and was tuned on short answers to web questions. Test it on your own data before relying on it.

## What I learned building it

NLI models learn from pairs of single sentences. Given a five-sentence passage, this one failed to recognise a sentence copied word for word from it. So the detector shows it only the three closest sentences, and backs it up with the word check. One model call per sentence also keeps it fast enough for a browser.

## Reproduce the numbers

```bash
pip install -r requirements-dev.txt
python benchmark/features.py         # downloads RAGTruth and scores 13,000 sentences, about 10 minutes on 4 cores
python benchmark/train_head.py       # fits the weights on training answers only
python benchmark/evaluate.py         # writes benchmark/results.json
python -m pytest                     # 18 tests
```

`benchmark/lettucedetect_reference.py` adds the LettuceDetect row. If you edit `web/examples.json`, run `python scripts/score_examples.py` afterwards.

## Folders

| Path | What it holds |
|---|---|
| `hallucination_detector/` | The Python package, including the fitted `weights.json` |
| `index.html`, `web/` | The browser demo. `web/detector.js` is a port of the Python code, and a test checks that they agree |
| `benchmark/` | Data loading, fitting, scoring and results |
| `tests/` | The tests |

## Credits

- Data: RAGTruth, MIT licence. It is downloaded when needed and not included here.
- Model: [nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall), Apache 2.0, in [ONNX form](https://huggingface.co/Xenova/nli-deberta-v3-xsmall).
- The passages in the examples are invented.
