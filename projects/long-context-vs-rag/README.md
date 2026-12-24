# Long context vs RAG benchmark

If a document fits in the model's context window, do you still need retrieval? This project asks the same 30 questions two ways and compares accuracy, speed and token use.

- **Full context:** the model reads the whole document, then the question.
- **RAG:** a retriever picks the 5 best-matching passages, and the model reads only those.

The document is the New Zealand Holidays Act 2003. A second round adds the longer Parental Leave and Employment Protection Act 1987, which has similar wording about leave, to see what happens when there is more to read and more to confuse.

Open `index.html` to see the results, estimate hosted-model costs, and read every answer side by side.

## Results

Model: Qwen3.5 2B (4-bit), on a 4-core CPU with no GPU.

| Setup | Correct | Wrong | Missed | Tokens read per question | First answer | Typical answer |
|---|---:|---:|---:|---:|---:|---:|
| RAG, one Act | 25/30 | 4 | 1 | 1,250 | 13 s | 14 s |
| Full context, one Act | 23/30 | 7 | 0 | 23,860 | 4.5 min | 9 s |
| RAG, two Acts | 22/30 | 7 | 1 | 1,224 | 14 s | 14 s |
| Full context, two Acts | 23/30 | 7 | 0 | 60,468 | 20 min | 21 s |

- **Accuracy was a tie.** Differences of one to three questions out of 30 can be chance.
- **RAG read 19 to 49 times less.** That decides the wait for the first answer, and most of the cost without caching.
- **Caching changes the picture for speed.** Once one Act had been read, full context answered faster than RAG, which has to read new passages for every question.
- **They fail differently.** RAG missed a fact when the search did not return its section. Full context found every single fact, but with two Acts it invented answers to two questions the text does not cover.

## How it works

| Part | What it does |
|---|---|
| `data/questions.json` | 30 questions: 12 single facts, 8 that need two or more facts, 4 that apply a rule to a case, and 6 the Act does not answer. Each answerable question names its section and quotes the wording that proves the answer. |
| `benchmark/document.py` | Loads the Acts and splits them by section. Sections over 300 words become several chunks. |
| `benchmark/retrieval.py` | Finds passages with BM25 keyword search and `bge-small-en-v1.5` embeddings, merged by reciprocal rank fusion. |
| `benchmark/models.py` | Runs a local model through llama.cpp, or Claude through the Anthropic API. The full-context method reads the document once and reuses it from cache. |
| `benchmark/grading.py` | Marks answers with fixed rules, so no second model is involved. Each answer is correct, wrong, or missed (it said the answer was not there when it was). |
| `benchmark/report.py` | Prints the summary table and writes the data for the results page. |

Both methods get the same instructions, model and temperature (0). Only the text they read differs.

## Run it

Python 3.10 or newer. The local run needs about 6 GB of free memory.

```bash
pip install -r requirements.txt
python -m pytest

# A quick check: 5 questions, RAG only
hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --local-dir models
python -m benchmark.run --model models/Qwen3.5-2B-Q4_K_M.gguf --corpus one_act --method rag --limit 5 --out results/quick.json

# The full benchmark: about 55 minutes on 4 CPU cores
python -m benchmark.run --model models/Qwen3.5-2B-Q4_K_M.gguf
python -m benchmark.report results/Qwen3.5-2B-Q4_K_M.json
```

To test Claude instead, sign in and pass a model ID. This costs money, and the cost calculator on the results page gives an estimate.

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m benchmark.run --claude claude-opus-5-6
python -m benchmark.report results/claude-opus-5-6.json
```

The Claude path is covered by a test with a simulated API. It has not been run against the real one. It asks the API to retry on a fallback model if a safety filter declines a request.

`report` rewrites `results/page-data.js`, so the page shows whichever run you reported last. The headline and commentary in `index.html` describe the Qwen3.5 2B run and need editing by hand for another model.

## Limits

- 30 questions on one topic, with one small model. A larger model could favour either method.
- Fixed rules can misjudge unusual wording. All 120 answers were read through, and the rules for three questions were tightened where a wrong or unfinished answer had passed.
- The question about working on a public holiday (q15) is marked strictly, because an answer must give the pay rate. Marking it loosely would add one correct answer to every setup except full context with one Act.
- Section citations were unreliable in every setup. Only 54% to 67% of answers cited a right section, so check them before relying on one.
- Claude wrote the questions and expected answers from the Act's wording. A test checks that each quoted passage is in the named section.

## Source text

The Acts come from [LawCodex](https://github.com/LawCodex/nz), which republishes official consolidations archived by the Internet Archive. The Holidays Act text is the version last amended on 20 December 2023 and archived on 12 July 2026. The Parental Leave Act text was last amended on 1 July 2026. New Zealand Acts carry no copyright. `scripts/prepare_data.py` rebuilds both files and removes the editorial amendment notes. This is a benchmark, not legal advice, so check [legislation.govt.nz](https://www.legislation.govt.nz) for the current law.
