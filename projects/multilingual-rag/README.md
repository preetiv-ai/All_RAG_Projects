# Multilingual RAG: English and te reo Māori

Ask a question in either language and search documents in both. The page quotes the best sentence it finds and links to the source. With your own Anthropic API key, Claude can write a full answer in the language you choose.

**Try it:** `https://preetiv-ai.github.io/multilingual-rag/` (after GitHub Pages is switched on, see below)

## The problem

RAG (retrieval-augmented generation) finds relevant text first, then answers from it. If the search step misses, the answer is wrong. Common search models that call themselves multilingual are weak in te reo Māori, so this project trains a small one.

## Results

How often the right passage came first out of 488, on 446 questions from [Belebele](https://huggingface.co/datasets/facebook/belebele), which people translated into both languages:

| Search method | English → English | English → Māori | Māori → English | Māori → Māori |
|---|---|---|---|---|
| Keyword search (BM25) | 81% | 28% | 19% | 49% |
| multilingual-e5-small, unchanged | 89% | 43% | 29% | 19% |
| LaBSE | 61% | 22% | 28% | 13% |
| Snowflake Arctic Embed M v2 | 90% | 37% | 26% | 32% |
| This project, meaning only | 89% | 59% | 51% | 46% |
| **This project, meaning and keywords** | **93%** | **59%** | **54%** | **59%** |

Right passage in the first five:

| Search method | English → English | English → Māori | Māori → English | Māori → Māori |
|---|---|---|---|---|
| Keyword search (BM25) | 92% | 37% | 41% | 65% |
| multilingual-e5-small, unchanged | 97% | 56% | 40% | 34% |
| LaBSE | 82% | 48% | 43% | 33% |
| Snowflake Arctic Embed M v2 | 96% | 46% | 37% | 43% |
| This project, meaning only | 97% | 77% | 64% | 61% |
| **This project, meaning and keywords** | **97%** | **77%** | **65%** | **73%** |

- The keyword weight was chosen on the other half of the questions.
- An earlier training recipe was scored on this test before the final one was chosen, so the scores may be slightly flattering.
- Any training sentence that shares six or more words in a row with the test was removed.
- The test covers general topics in translated, formal Māori. Everyday Māori, dialects and spelling without macrons were not measured.
- A second, small check uses 25 hand-made questions about the New Zealand documents, in each language (`data/questions.json`). The right article was in the top six for 22 of 25 in English and 20 of 25 in Māori. The quoted sentence itself held the expected answer for 16 and 13. The wording was written by Claude and has not been checked by a fluent speaker, so treat it as a smoke test.

## How it works

| Step | What happens | Where |
|---|---|---|
| Split | Articles are cut into passages of about 45 to 95 words | `scripts/build_corpus.py` |
| Embed | Each passage and sentence becomes 384 numbers | `scripts/build_index.py` |
| Search | The question is embedded in the browser. Meaning and keyword scores are put on one scale per language and added | `rag.js` |
| Quote | The closest sentence is shown, word for word | `rag.js` |
| Generate (optional) | Claude answers from the passages found, with citations | `claude.js` |

**How the model learned Māori.** It starts from `multilingual-e5-small`, which already knows English well. A frozen copy reads the English half of a sentence pair. The model in training reads the Māori half and learns to give the same 384 numbers. This is called knowledge distillation. The vocabulary was also cut from 250,000 word pieces to about 31,000, so the download is 34 MB instead of 118 MB.

## Put it on GitHub Pages

1. Put the contents of this folder in the root of a public repository named `multilingual-rag`. Every file is under GitHub's 25 MB browser-upload limit.
2. In the repository, open **Settings**, then **Pages**. Choose **Deploy from a branch**, `main`, `/ (root)`, and save.
3. Open the link above after a minute or two.

To run it on your computer: `python3 -m http.server` in this folder, then open `http://localhost:8000`. Opening `index.html` directly will not work.

## The Claude option

It uses `claude-opus-5-6` through the official SDK. The key stays in the open tab, goes only to Anthropic and is never stored. If a safety check declines a request, the API retries it on a fallback model. Claude Opus 5.6 requires 30-day data retention. Do not put a key in the code, because the page is public.

## Rebuild it

Each script says at the top what it needs.

```
pip install -r scripts/requirements.txt
python scripts/select_pairs.py eng_Latn-mri_Latn.gz work
python scripts/train.py work checkpoint
python scripts/export_model.py checkpoint model
python scripts/build_corpus.py mi.parquet simple.parquet data/corpus.json
python scripts/build_index.py
python scripts/benchmark.py work
python scripts/make_results.py
node scripts/evaluate_app.mjs --verbose
```

To use your own documents, replace `data/corpus.json` (fields `id`, `lang`, `title`, `text`, `url`) and run `build_index.py`.

## Limits

- The quote is the closest sentence, not a checked answer. If the documents do not cover a question, the page still shows its nearest match.
- Wikipedia articles can be wrong or out of date. For tikanga, iwi history or Treaty matters, use iwi and official sources.
- The language check only chooses between English and Māori.
- The live Claude call was tested against a stand-in, not the real service, because no API key was available when this was built.

## Sources and licences

| What | Source | Licence |
|---|---|---|
| Documents | Māori Wikipedia and Simple English Wikipedia, 1 November 2023 (`wikimedia/wikipedia`) | CC BY-SA 4.0 |
| Base model | `intfloat/multilingual-e5-small` | MIT |
| Training pairs | NLLB mined pairs (`allenai/nllb`), NTREX-128 | ODC-BY, CC BY-SA 4.0 |
| Test | Belebele (not included here) | CC BY-SA 4.0 |
| Libraries in `vendor/` | ONNX Runtime Web, Hugging Face Tokenizers, Anthropic SDK | MIT, Apache 2.0, MIT |

Much of the training text was collected from public web pages, including Māori-language sites. If you plan to use the model beyond learning, look at Māori data sovereignty guidance such as [Te Mana Raraunga](https://www.temanararaunga.maori.nz/) first.
