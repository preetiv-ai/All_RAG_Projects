# GraphRAG over the Kubernetes documentation

Some questions need two facts from two different pages. "How many times are the objects that a CronJob creates retried?" needs *a CronJob creates Jobs* and *a Job retries 6 times by default*. The passage with the second fact never says CronJob, so plain search misses it. This project builds a knowledge graph from the docs and uses it to find the concept you didn't name (Job) and the page it leads to.

## Try it

**In a browser:** open `graph.html` through GitHub Pages, or run `python -m http.server` in the repo folder and go to http://localhost:8000/graph.html. No key or install needed.

**In a terminal** (Python 3.11+):

```bash
pip install -r requirements.txt
python -m graphrag.cli "How many times are the objects that a CronJob creates retried before they are considered failed?"
python -m graphrag.cli --plain "..."    # the same question with plain search
python -m graphrag.cli --claude "..."   # Claude writes the answer from the passages found
```

`--claude` needs credentials: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`. It uses Claude Opus 5.6, which needs 30-day data retention.

## How it works

1. **Ingest.** 2,534 passages from the Kubernetes concept pages and glossary, split by heading.
2. **Concepts.** 569 entities taken from the docs: glossary terms, API kinds, and field names that appear in more than one passage.
3. **Relations.** Verb rules turn sentences into typed links such as `CronJob -creates-> Job`, each with its source sentence. There are 1,807.
4. **Walk.** Start at the concepts in the question and the best plain hits, then spread along the graph (personalised PageRank). High scorers you didn't name are the *bridges*.
5. **Paths.** For each bridge, score pairs of passages that both mention it by how much of the question they cover *together*.
6. **Fuse** those passages with the plain ranking.

## Results

Share of held-out questions with **every** needed fact in the top results:

| Retriever | Two facts, top 5 | Two facts, top 10 | One fact, top 5 | One fact, top 10 |
|---|---|---|---|---|
| Keyword (BM25) | 35% | 39% | **100%** | **100%** |
| Keyword + graph | **43%** | 57% | 75% | 83% |
| Embeddings (bge-small) | 13% | 17% | 83% | 100% |
| Embeddings + graph | **43%** | 48% | 75% | 83% |
| Both (hybrid) | 35% | 48% | **100%** | **100%** |
| Hybrid + graph | **43%** | **61%** | 83% | 92% |

What this shows:

- **The graph helps when an answer takes two passages.** It lifted all three base retrievers.
- **It costs you on simple questions,** because linked passages push direct hits down. A real system should send only multi-step questions to the graph.
- **The gain comes from the graph's structure, not only from pairing passages.** Pairing with no shared concept required got 26% at top 5, worse than plain keyword search.
- **The typed relations add almost nothing here.** Using only "this passage mentions this concept" links scored 43% and 57% too. The rules are noisy: in a random sample of 50 relations, about 27 looked right. Better extraction is the obvious next step, and `llm_extract.py` does it with Claude.

### Limits

- The test set is small: 23 two-fact and 12 one-fact questions. Only the gain over embeddings alone is statistically clear (7 questions gained, 0 lost, p = 0.016). The gain over keyword search (3 gained, 1 lost at top 5) could be chance.
- Settings were tuned on 66 other questions. A first version did well in tuning but not on its held-out set, so those questions joined the tuning set and the 35 test questions were written fresh, before the final version ran.
- Claude wrote the questions and the evidence patterns, knowing how the retriever works. They are not real user queries.
- This measures retrieval, not the wording of answers. The Claude steps are tested against a stand-in, not the live API.

## Rebuild it

```bash
git clone --depth 1 https://github.com/kubernetes/website
python -m graphrag.ingest website     # data/chunks.json, data/glossary.json
python -m graphrag.graph              # data/graph.json
python -m graphrag.evaluate           # about 2 minutes, downloads a 34 MB embedding model
python -m pytest                      # includes a check that the browser ranks exactly like Python
```

New docs can change passages that the questions rely on. The evaluation stops and names any question whose evidence has gone.

To extract relations with Claude (one paid request per passage, so try a few first):

```bash
python -m graphrag.llm_extract --limit 50
python -m graphrag.graph --claude
```

## Files

`graphrag/` is the pipeline. `engine.js` is the browser copy of the retriever. `eval/` holds the questions and results. `data/` holds the built corpus, graph and embeddings.

## Credit

Documentation text © The Kubernetes Authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from [kubernetes/website](https://github.com/kubernetes/website) at commit `d3012143` (2026-12-23). Code blocks were removed and the text was split into passages. The path idea builds on [HippoRAG](https://arxiv.org/abs/2405.14831).
