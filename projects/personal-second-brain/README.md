# Personal second brain

Ask your own notes and PDFs a question in plain words. You get an answer that names the file and page it came from, or a clear "I could not find this in your notes."

![An answer with its source passages](screenshot.png)

There are two ways to use it:

| | Web page (GitHub Pages) | On your computer |
|---|---|---|
| Setup | None | Python and [Ollama](https://ollama.com/download) |
| Gives you | The closest passage, with the best sentence marked | A written answer with sources |
| Reads | `.md`, `.txt`, `.pdf` | Also Word, PowerPoint, EPUB, notebooks, code and browser bookmarks |
| Your files | Read inside the tab, forgotten when it closes | Indexed once, then only changes are read |

The page starts with 25 made-up sample notes. **Keep your own notes out of this repository.** The page never uploads files you drop on it, but it does download its search model from Hugging Face and a library from jsDelivr. The computer version talks only to Ollama on the same machine, so your notes stay there.

## Run it on your computer

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text     # search by meaning, about 0.3 GB
ollama pull qwen3:8b             # writes the answers, about 5 GB

python -m kb index               # reads the sample notes
python -m kb ask "What does the team plan cost per seat?"
python -m kb serve               # the same page at http://127.0.0.1:8045
```

To use your own files, copy `config.example.toml` to `config.toml` and change `roots`. Both `config.toml` and the index in `data/` are git-ignored. Your folders are only ever read.

Run `python -m kb index` again after adding or editing notes. `python -m kb where "words"` is plain keyword search and needs no AI. On a machine with less memory, set `chat = "qwen3:4b"`.

## How it works

1. **Split.** Notes are cut at their headings and PDFs at their pages, so every passage has a place to cite.
2. **Embed.** A small model turns each passage into a list of numbers (a vector) that captures its meaning. Similar meanings get similar vectors.
3. **Search twice.** Keyword search finds exact names and codes. Vector search finds the same idea in other words. The ranking is the vector similarity plus a small bonus for shared words.
4. **Answer.** The local model sees only the best six passages and must cite each claim.
5. **Check.** Plain code then flags any claim without a source and any number that is not in the passage it cites. It cannot catch a wrong claim that has no number in it.

Vectors sit in the same SQLite file as the text. Comparing against all of them took about a second on a test library of 106,000 passages, so there is no separate vector database to run.

| File | Job |
|---|---|
| `kb/scan.py`, `kb/extract.py` | Find files, read text, remember page or heading |
| `kb/vectors.py` | Make and search vectors |
| `kb/ask.py` | Merge searches, write and check the answer |
| `kb/server.py` | The local page |
| `web/brain.js` | The same search, written for the browser |

## Results

Measured on the sample notes with questions that were not used for choosing settings: 24 with an answer in the notes and 6 without.

| Written answers (`qwen3:8b`) | |
|---|---|
| Right answer | 24 of 24 |
| Cited the right passage | 24 of 24 |
| Said "not found" when the notes do not say | 6 of 6 |

The first run scored 23 of 24. The miss showed that a date in a note's main title was lost when the note was split, so the splitter was fixed and everything was measured again. That makes the 24 slightly generous.

| Right passage found | First | In the top 3 |
|---|---|---|
| Keyword search | 21 of 24 | 23 of 24 |
| Vector search | 23 of 24 | 24 of 24 |
| Both, computer version | 22 of 24 | 24 of 24 |
| Both, web page | 22 of 24 | 24 of 24 |

The sample is small and tidy, so expect lower scores on a large, messy library. On this set the keyword bonus did not beat vectors alone. It is kept for exact names and codes, and as the fallback when no model is running.

On the 6 questions without an answer, the web page said "not found" for only 2.

## Limits

- Scanned PDFs have no text to read. `python -m kb stats` lists how many need text recognition (OCR) first.
- The web page cannot tell when an answer is missing as well as the full version can. It shows the closest passage, so read it before trusting it.
- Each question stands alone. It does not remember the previous one.
- The page's search model is trained on English.

## Tests

```bash
pip install pytest httpx
python -m pytest                      # no Ollama needed
python -m eval.run --answers          # the results above, needs Ollama
```

The PDF reader in `web/vendor/` is Mozilla's pdf.js, under the Apache 2.0 licence.
