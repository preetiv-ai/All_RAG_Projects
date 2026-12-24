# NZ visa rules bot

Ask a question about New Zealand visa rules and get an answer that cites the official text. It runs as a static page, so GitHub Pages can host it with no server.

**This is not legal or immigration advice, and it is not run by Immigration New Zealand.** For advice about your own case, use a [licensed immigration adviser](https://www.iaa.govt.nz/) or a lawyer.

## Try it

Open `docs/index.html` through GitHub Pages, or on your computer:

```
python -m http.server --directory docs
```

The first visit downloads two search models, about 46 MB. Until they load, search uses keywords only.

- **Without an API key** it shows the sections of law that best match your question.
- **With a Claude API key** (Answer settings) Claude writes a plain-English answer and cites each fact. The key is kept in the tab's memory only. Your question and the matching passages go to Anthropic, and your account is charged. The model is Claude Opus 5.6, which requires 30-day data retention.

## How it works

1. `faqbot/ingest.py` splits the source text into sections, and `faqbot/chunk.py` splits those into passages.
2. `faqbot/index.py` embeds the passages (all-MiniLM-L6-v2), stores them in ChromaDB and exports the same index to `docs/data/index.json`.
3. For each question, BM25 and vector search each pick 25 passages. Reciprocal rank fusion merges them, and a cross-encoder (ms-marco-MiniLM-L-6-v2) reorders them.
4. If nothing scores high enough, the bot says it couldn't find an answer.
5. Questions about someone's own chances or case also get a note pointing to licensed advisers.

`faqbot/retrieve.py` runs this in Python with ChromaDB. `docs/js/retrieval.js` runs the same steps in the browser.

## Results

27 answerable questions in `eval/questions.json`, scored by whether the right section comes back. The questions and expected sections were written by Claude while building the bot, and three everyday words (such as NZeTA) were mapped to legal terms after seeing the first results, so treat the scores as a rough guide.

| Search | Right section first | In the top 6 | MRR |
|---|---|---|---|
| BM25 | 33% | 70% | 0.47 |
| ChromaDB | 56% | 74% | 0.65 |
| Hybrid | 48% | 89% | 0.64 |
| Hybrid + reranker | **78%** | **89%** | **0.84** |

Three off-topic questions are correctly left unanswered. Run it again with `python -m eval.run_eval`.

## What it knows

- Immigration Act 2009, Parts 1 to 11, as at 10 July 2026
- Immigration (Visa, Entry Permission, and Related Matters) Regulations 2010, copied 19 October 2026

The text comes from [legalese/commons](https://github.com/legalese/commons), which took it from the official New Zealand Legislation API. New Zealand legislation has no copyright. The fee and levy tables are missing from that copy.

It does **not** know current fees, processing times or the requirements for each visa type. Those are on Immigration New Zealand's website, whose [terms of use](https://www.immigration.govt.nz/formshelp/site-information/terms-of-use) ban robots and scrapers, so this project doesn't crawl it.

### Add Immigration New Zealand pages

Its text can be reused under a Creative Commons Attribution licence, so you can add pages that you save by hand:

1. Open a visa page in your browser, choose Save As, "Web page, HTML only", and put the file in `data/saved_pages/`.
2. Run `python -m faqbot.ingest`, then `python -m faqbot.index`.
3. Commit `docs/data/index.json`.

Each saved page is cited with its own web address and the date you saved it. Visa text: Immigration New Zealand, CC BY 3.0 NZ.

## Set up

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m faqbot.ingest
python -m faqbot.index
python -m pytest
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m faqbot.answer "How long is an NZeTA valid for?"
```
