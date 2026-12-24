# Code RAG

Ask how something works in a real codebase and get the function that does it, with file and line numbers. The example codebase is [Flask](https://github.com/pallets/flask) 3.1.2: 392 functions, methods, classes and modules.

"RAG" (retrieval-augmented generation) means: search first, then let a language model answer using only what the search found.

## Try it

**In the browser.** Turn on GitHub Pages for this repository (Settings, Pages, deploy from the main branch) and open the `code-rag/` folder of the site. To run it on your own computer:

```
python -m http.server 8000      # inside this folder, then open http://localhost:8000
```

The page works without an account. It shows the best function, what calls it, what it calls, and its code. If you paste in an Anthropic API key, Claude also writes an explanation, and the page checks its citations. The key stays in the tab's memory.

The example questions work at once. Your first own question downloads a 34 MB search model.

**On the command line.**

```
pip install -r requirements.txt
python -m code_rag ask "How is the session cookie signed?" --no-llm

ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m code_rag ask "How is the session cookie signed?"
```

Answers use Claude Opus 5.6, which needs an account with 30-day data retention. Set `CODE_RAG_MODEL` to use another model. If a safety filter wrongly declines a question, the API retries it on another Claude model.

**On your own Python project.**

```
python -m code_rag index path/to/project --subdir src --out my-index
python -m code_rag ask "Where are invoices totalled?" --index my-index
```

## How it works

1. **Split by function** (`chunker.py`). Python's own parser finds where each function starts and ends. It also records which functions call which.
2. **Search three ways** (`retriever.py`). By name ("explain `url_for`"), by keyword (BM25), and by meaning (embeddings). The rankings are merged with reciprocal rank fusion.
3. **Follow the calls.** Functions one call away from the best match are added. "How is the session cookie signed?" finds `open_session`, and following its calls brings in `get_signing_serializer`, which does the signing.
4. **Answer with citations** (`answer.py`). Claude sees only those sources and cites lines such as `[S1 L339-341]`.
5. **Check the answer.** Code, not another model, confirms that each cited line was in the sources and that each name in backticks appears there.

## Results

26 test questions, each with the correct function chosen by hand before running the search:

| Search | Right function first | In the top 5 |
|---|---|---|
| Keyword only (BM25) | 10 of 26 | 16 of 26 |
| Meaning only (embeddings) | 17 of 26 | 22 of 26 |
| All three merged | 17 of 26 | 22 of 26 |

- When the question names the function, all 6 of 6 came first. When it only describes the behaviour, 11 of 20 came first and 16 of 20 were in the top 5.
- Merging did not beat meaning search on this test. The name lookup is there for exact names and for spotting names that do not exist, and keywords are the fallback when the model cannot load.
- Off-topic questions: 11 of 12 were flagged. 2 of the 26 real questions were flagged by mistake, so the page still shows the closest matches.

**Splitting by function against splitting every 40 lines**, using meaning search and the top 5 results:

| Chunks | Found the start of the right code | Found all of it in one piece |
|---|---|---|
| Every 40 lines | 21 of 26 | 9 of 26 |
| One per function | 22 of 26 | 22 of 26 |

Both find the right place. Fixed chunks usually return only part of the function.

**How the test was kept fair.** The first version weighted keywords equally and scored worse than meaning search alone on its test questions. Those questions then became tuning questions (42 in total), and 26 new ones were written for the numbers above. With 26 questions, a difference of one or two means little.

Reproduce it with `git clone --branch 3.1.2 https://github.com/pallets/flask`, then `python eval/run.py --repo flask`.

## Limits

- The quality of Claude's written answers has not been measured. The tests use a stand-in for the API.
- The citation check shows that the lines exist, not that they support the sentence.
- Call links are partial. Python decides many calls while running, so unclear ones are left out.
- The embedding model reads the first 512 tokens of a chunk, so the end of a very long function is found by keyword only.
- Python code only.

## Files

`code_rag/` Python package · `web/` and `index.html` the page · `index/` the prebuilt Flask index · `eval/` questions and results · `tests/` run with `python -m pytest`

Flask's code in `index/` is © Pallets, BSD-3-Clause (`index/FLASK_LICENSE.txt`). `web/anthropic.js` is the bundled Anthropic SDK, MIT.
