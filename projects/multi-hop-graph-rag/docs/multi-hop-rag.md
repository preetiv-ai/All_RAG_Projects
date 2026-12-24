# Multi-Hop RAG

Answers questions that need several searches, where each search depends on the answer to the one before.

> **Into what river does the river that Thuli River turns into flow?**
>
> 1. What is the name of the river that Thuli River turns into? → *Shashe River*
> 2. Into what river does **Shashe River** flow? → *Limpopo River*

Ordinary RAG searches once with the whole question. In this test question, it stopped at the Shashe River, because its search missed one of the two passages needed.

## How it works

1. **Plan.** The model splits the question into single-fact lookups, and `#1` stands for the first answer. If a lookup's answer is never used later, the chain is broken, and the model is told where and asked again.
2. **Resolve.** Earlier answers replace `#1`, `#2`, so the next search names a real thing.
3. **Retrieve.** Each lookup gets its own top 5 passages. BM25 and embedding rankings are fused by rank, with the search code from GraphRAG.
4. **Read.** The model answers the lookup and names the passage that proves it. An answer without a passage is rejected. If nothing is found, it searches once more with a wider query, then stops instead of guessing.

The loop is in [`multihop/pipeline.py`](../multihop/pipeline.py).

## Results

40 held-out questions, answered by a small free model (Qwen3-4B) on a CPU:

| Method | Found all the evidence | Exact answer | Word overlap (F1) | Passages read |
|---|---|---|---|---|
| Ordinary RAG, 5 passages | 28% | 38% | 46% | 5.0 |
| Ordinary RAG, same number of passages as multi-hop | 43% | 35% | 44% | 11.4 |
| **Multi-hop RAG** | **68%** | **43%** | **51%** | 11.4 |

Found all the evidence, by number of hops:

| Method | 2 hops (20) | 3 hops (12) | 4 hops (8) |
|---|---|---|---|
| Ordinary RAG, 5 passages | 45% | 17% | 0% |
| Ordinary RAG, same number of passages | 60% | 33% | 13% |
| **Multi-hop RAG** | **85%** | **58%** | **38%** |

- **Hopping finds evidence that one search misses,** even when both read the same number of passages. Against ordinary RAG with the same number of passages, it gained 11 questions and lost 1 (p = 0.006).
- **The gain in correct answers is too small to trust.** It gained 8 questions and lost 5 against the same baseline (p = 0.58), so this could be chance.
- **Errors carry forward.** One wrong answer early on sends every later search the wrong way. For example, "Which country has emus?" was never asked, so the conscription question was answered for Vietnam instead of Australia.
- **Planning and reading are the weak points, not search.** With the dataset's own steps and correct answers in between, the same search finds all the evidence for 90% of the questions.

### Limits

- The test is small, and MuSiQue's questions are built by joining single facts, so some read oddly.
- Exact match is strict. "April 1191" counts as wrong when the dataset says "1191".
- The planning prompt was adjusted on separate practice questions before this run. The first 9 or so test questions had already been run once with the same prompts, to check speed, and nothing was changed because of them except that the search code was swapped for GraphRAG's.
- The Claude option has only been tested against a stand-in, not the live API.

## Try it in the browser

Open `multihop.html` through GitHub Pages. It has four tabs:

- **Compare the two** replays the test runs of ordinary and multi-hop RAG side by side.
- **Hop by hand** lets you do the searching yourself.
- **Ask your own** runs the loop live with your Anthropic API key. The key goes only to Anthropic and is not stored.
- **Results** shows the tables above, split by number of hops.

The browser version searches with BM25 only. To run it on your machine, run `python -m http.server` in the repo folder and open http://localhost:8000/multihop.html.

## Run it in Python

```bash
pip install -r requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m multihop "What year did the author of Prince Prigio die?"
python -m multihop "What year did the author of Prince Prigio die?" --single   # ordinary RAG
```

It uses `claude-opus-5-6`. Set `MULTIHOP_MODEL` to use another Claude model.

To run without an API key, start a [llama.cpp](https://github.com/ggml-org/llama.cpp) server and add `--llm local`:

```bash
llama-server -hf unsloth/Qwen3-4B-GGUF:Q4_0 -c 24000 -np 4 --port 8080
python -m multihop "What year did the author of Prince Prigio die?" --llm local
```

## Test and evaluate

```bash
python -m pytest
node --test tests/test_multihop_browser.mjs                        # the browser search must match Python's
python -m multihop.evaluate --llm local --split test --workers 1 # or --llm claude
python -m multihop.export_web eval/multihop/test-local-hybrid.json # load new results into the page
```

Tune on `--split dev`. There are 60 more unused questions in `--split spare`.

## Data

124 questions and 2,168 passages sampled from the [MuSiQue](https://github.com/StonyBrookNLP/musique) answerable dev set (Trivedi et al., 2022, CC BY 4.0). The passages come from Wikipedia. Every sampled question's passages are pooled into one corpus, so each search has to pick from all of them. `multihop/build_corpus.py` rebuilds it.
