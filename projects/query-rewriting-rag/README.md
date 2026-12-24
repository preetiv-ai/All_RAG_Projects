# Query-Rewriting RAG

People ask follow-ups like "what about for kids?". A search engine can't tell what that refers to, so it finds the wrong passages. This project has an LLM rewrite each follow-up into a full question before searching, then measures whether that helps.

**Result: Hit@5 rose from 39.0% to 44.7% on 436 follow-up questions** (+5.7 points, 95% interval +2.1 to +9.5), using a 1.5-billion-parameter model on a 4-core CPU with no GPU.

Open `docs/index.html` to browse every question: what was typed, what the model rewrote it to, and what each version found.

## Results

Hit@5 is the share of questions with at least one relevant passage in the top five. These are follow-up questions from the test split.

| Search query | Keyword (BM25) | Meaning (dense) | Hybrid |
|---|---|---|---|
| Original message | 34.2% | 36.5% | 39.0% |
| All user messages joined, no LLM | 26.8% | 25.9% | 28.2% |
| **LLM rewrite** | **39.0%** | **40.4%** | **44.7%** |
| Original and rewrite results merged | 39.7% | 40.8% | 42.9% |
| Human-written rewrite | 42.4% | 41.3% | 46.6% |

What the numbers show:

- **Joining the whole conversation made search worse.** Old topics drown out the new question. The gain comes from the rewriting, not from adding more text.
- **Rewriting also breaks some questions.** With hybrid search it fixed 52 and broke 27. Merging the original and rewritten results fixed 32 and broke 15, so it is the safer choice when a wrong rewrite is costly.
- **First questions gain nothing.** There is no conversation to resolve, so the code skips the model call. Over all 503 test questions the gain is 5.0 points.
- The gain for any single topic is less certain, because each has only 95 to 134 follow-ups. See `results/scores-test.json`.

## How it works

1. `qrag/rewrite.py` gives the LLM the last three exchanges and asks for a standalone question. Empty, very long or off-topic output is discarded and the user's own words are used.
2. `qrag/retrieve.py` searches with BM25 (keywords) and small static embeddings (meaning), then merges the two lists with reciprocal rank fusion.
3. `ask.py` answers from the top five passages, with citations.

## Run it

```bash
pip install -r requirements.txt
```

Choose a model:

- **Local and free:** install [Ollama](https://ollama.com), then run `ollama pull qwen2.5:1.5b`.
- **Claude API:** `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`, then add `--backend claude` to the commands below. It uses Claude Opus 5.6, which keeps requests for 30 days, and API use is billed.

```bash
python ask.py --domain govt                   # chat, and see each rewritten query
python ask.py --domain govt --no-rewrite      # compare with rewriting off
python -m pytest                              # tests, no model or download needed
```

The first run downloads one topic (about 20 to 45 MB) and the embedding model, then builds the index.

Repeat the measurement with the saved rewrites, or make new ones:

```bash
python evaluate.py score --rewrites results/rewrites-qwen2.5-1.5b-instruct-q4_k_m.json
python evaluate.py rewrite --backend local
python build_demo.py --rewrites results/<your file>.json
```

## How it was measured

- **Data:** [IBM's MTRAG benchmark](https://github.com/IBM/mt-rag-benchmark): 777 questions from multi-turn conversations written by people, with passages labelled by people, over 366,479 passages from Wikipedia, IBM Cloud docs, personal finance and US government sites. Each question searches its own topic.
- **Split:** the prompt and safeguards were written using 274 questions. The results come from the other 503, split so that no conversation is on both sides.
- **Interval:** a bootstrap that resamples whole conversations, because questions in one conversation are related.
- **Model:** Qwen2.5-1.5B-Instruct, 4-bit (Q4_K_M), temperature 0, run with llama.cpp.

## Limits

- The conversation history contains the benchmark's corrected answers. In a live chat the history holds the model's own answers, which may be wrong.
- People labelled only some of the relevant passages, so a "miss" can still be a useful passage. Compare the rows with each other rather than reading them as absolute quality.
- The 1.5B model rewrites well but writes weak final answers. Use a larger model for `ask.py`.
- The Claude backend was checked against a stand-in server, not the live API, so there are no Claude results here yet.

## Credit

MTRAG is by IBM Research (Apache 2.0). `docs/data.js` contains short extracts from its questions and passages.
