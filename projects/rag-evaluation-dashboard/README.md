# RAG evaluation dashboard

A Streamlit page that compares five ways to search, using the same 380 questions about six sets of documents. Every question has a known answer passage, so each search can be marked right or wrong.

**Result:** hybrid search with a reranker did best. It had all the evidence in its top five for 74% of questions, counting each set of documents equally, against 71% for meaning search and 63% for keyword search. The lead over meaning search is small (3.4 points, 95% range 0.2 to 7.2), and no search won on every set. On the Kubernetes docs, plain keyword search was as good as anything.

A small model then answered 72 of the questions from what three of the searches found. It was right 65% of the time when all the evidence was there and 16% when some was missing. The three searches ended up almost level: 34, 34 and 36 right answers.

## Open it

```
pip install -r requirements.txt
streamlit run app.py
```

The page reads saved results, so it needs no model, no API key and no internet access.

To put it online for free, sign in to [Streamlit Community Cloud](https://share.streamlit.io/), choose "Create app", and give it this repository, the branch `main` and the file `projects/rag-evaluation-dashboard/app.py`.

## What it shows

- **Search results:** the score of each search with its 95% range, the score on each set of documents, what happens when more results are read, and the time each search takes.
- **Answers:** whether a small model got 72 of the questions right from what three of the searches found.
- **Question by question:** every question, which searches found its evidence, and the passages each one returned.

## The questions

They come from the other projects in this repository, which are read from the folders next to this one.

| Documents | Questions | Passages | From |
| --- | --- | --- | --- |
| Flask source code | 68 | 392 | `code-rag` |
| NZ visa law | 27 | 1,018 | `nz-immigration-faq-bot` |
| NZ holidays law | 24 | 344 | `long-context-vs-rag` |
| Personal notes | 36 | 64 | `personal-second-brain` |
| Kubernetes docs | 101 | 2,534 | `multi-hop-graph-rag` |
| Wikipedia chains (MuSiQue) | 124 | 2,168 | `multi-hop-graph-rag` |

## The searches

Keyword (BM25), meaning (`bge-small-en-v1.5`), hybrid (both lists merged by rank), and a reranker (`ms-marco-MiniLM-L-6-v2`) on top of the keyword and hybrid lists. All use default settings and none was tuned on these questions. The scores are for these five setups. They are not the scores of the projects the documents came from.

## Run the tests again

```
pip install -r requirements-run.txt
python -m ragdash.search_run
python -m ragdash.judge_run --model qwen3.5:2b --judge qwen3.5:4b
```

The first command scores the searches and takes about 10 minutes without a graphics card. The second needs a local model server such as [Ollama](https://ollama.com/). It writes the answers with one model and grades them with another.

The saved answers were written by Qwen3.5-2B and graded by Claude Opus 5.6 in a working session, using the same question, evidence and three grades as the script. Qwen3.5-4B was tried as the judge first, but it marked right answers wrong, so check a small judge's grades before you trust them. No person has checked the grades. The script's own grading step has only been run on a few questions.

To add a set of documents, write a function in `ragdash/testsets.py` that returns the passages and the questions, and add it to `BUILDERS`. To add a search, add a method to `Searcher` in `ragdash/strategies.py` and its name to `NAMES`.

Check the code with `python -m pytest`.
