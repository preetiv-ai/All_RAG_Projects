# Multi-hop and graph RAG

Two ways to answer questions whose facts sit in different passages, where ordinary RAG searches once and misses some of them.

| Project | Idea | Corpus | Read more |
|---|---|---|---|
| **Multi-Hop RAG** | Split the question into steps, and use each answer to write the next search | 2,168 Wikipedia passages from MuSiQue | [docs/multi-hop-rag.md](docs/multi-hop-rag.md) |
| **GraphRAG** | Build a knowledge graph first, then follow its links in a single search | 2,534 Kubernetes documentation passages | [docs/graph-rag.md](docs/graph-rag.md) |

Both use the same keyword search, embeddings and rank fusion, from `graphrag/`. They were tested on different corpora and questions, so their scores can't be compared with each other.

## Try them

In **Settings > Pages**, choose **Deploy from a branch**, then `main` and `/ (root)`. The site opens on a page that links to both demos.

On your machine, run `python -m http.server` in this folder and open http://localhost:8000.

## Run and test

```bash
pip install -r requirements.txt
python -m graphrag.cli "How many times are the objects that a CronJob creates retried before they are considered failed?"
python -m multihop "What year did the author of Prince Prigio die?"   # needs an Anthropic API key or a local model
python -m pytest
node --test tests/test_multihop_browser.mjs
```

## Credits

- `data/` includes [Kubernetes documentation](https://github.com/kubernetes/website), © The Kubernetes Authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), trimmed and split into passages.
- `data/multihop/` is sampled from [MuSiQue](https://github.com/StonyBrookNLP/musique) (Trivedi et al., 2022), CC BY 4.0. Its passages come from Wikipedia.
