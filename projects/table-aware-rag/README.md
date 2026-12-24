# Table-Aware RAG

Ask questions about tables inside PDFs. You get the value and the exact cell it came from.

Normal RAG flattens a PDF to text, so `29,050` arrives with no sign that it means Utah, 2005–06. This project finds the tables, works out which headers sit over each number, and stores every row with its own headers attached.

## Try it

**In the browser:** open `docs/index.html`, or turn on GitHub Pages. No server, key or AI model is needed.

**On your own PDF:**

```bash
pip install -r requirements.txt
python -m tablerag report.pdf "What was total revenue in 2024?"
```

Add `--reader local` for a small free model (`pip install llama-cpp-python`, 1.1 GB download), or `--reader claude` for Claude (`pip install anthropic`, then `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`). Claude costs money per question and has not been tested here.

## Results

Test set: 67 real US and EU government PDFs with hand-checked tables (ICDAR 2013). Odd-numbered PDFs were used for tuning. The scores below are only from even-numbered ones.

**Answers, 50 questions**

| Method | Right |
|---|---|
| Plain-text RAG + Qwen2.5-1.5B | 16 |
| Table-aware RAG + the same model | 30 |
| Table-aware, cell lookup with no model, word search only (the web page) | 38, with 8 wrong and 4 "not found" |
| Same, with word search and embeddings | 40, with 6 wrong and 4 "not found" |

Both AI rows used the same search method, prompt and text budget. Plain text found the right PDF for 49 of the 50 questions, so its misses come from reading the table, not from finding the document.

**Reading the tables**

| Method | Precision | Recall | F1 |
|---|---|---|---|
| This project | 0.951 | 0.955 | 0.953 |
| pdfplumber, default | 0.612 | 0.565 | 0.588 |
| pdfplumber, text mode | 0.172 | 0.598 | 0.267 |

## How it works

1. **Find tables** (`tablerag/extract.py`). A drawn grid gives the cells directly. Most government tables have no grid, so columns come from the vertical gaps that stay empty down the block.
2. **Work out headers.** `2005` centred over four columns is attached to all four. Indented rows are linked to the row above them.
3. **Index rows.** Each row becomes one chunk: `Table 14 … | West: Utah | Actual 2005–06 = 29,050; …`
4. **Search.** BM25 plus MiniLM embeddings, joined by rank.
5. **Answer** (`tablerag/lookup.py`). Pick the best row and column and read the cell. It also handles "which is highest" and "how much more". If too few words of the question match, it says "not found".

## Limits

- Scanned PDFs need OCR first.
- It can pick the wrong one of two similar tables. This is the most common mistake: asked what percent of students borrowed, it may read the table that splits borrowers by type.
- A wrong answer can look confident, so check the highlighted cell.
- The questions were written by Claude from the hand-checked tables, and 50 is a small set. Treat gaps of two or three as noise.
- One extraction bug was found by a unit test after the first scoring and fixed. The scores were re-run: answers did not change and F1 moved from 0.952 to 0.953.

## Reproduce

```bash
pip install -r requirements.txt -r requirements-dev.txt
python scripts/fetch_corpus.py          # downloads the PDFs
python eval/extraction.py               # table-reading scores
python eval/lookup_eval.py test         # cell lookup; add --bm25 for the web page's version
python eval/reader_eval.py test         # both AI rows; needs llama-cpp-python, about 15 minutes on 4 cores
python scripts/build_site.py            # rebuilds docs/data.js
python -m pytest                        # includes a check that the web page matches the Python code
```

The PDFs are not stored here. They come from a pinned commit of [tabula-java](https://github.com/tabulapdf/tabula-java).
