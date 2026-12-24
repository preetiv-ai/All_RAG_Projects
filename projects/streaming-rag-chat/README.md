# Streaming RAG chat UI

A chat page that answers questions from your documents. The answer appears word by word, next to the passages it came from.

![An answer with its passage open beside it](screenshot.png)

**What it teaches:** token streaming, Server-Sent Events (SSE), time to first token, stopping a model mid-answer, and grounded answers with citations.

## Try it

| Where | How | Who writes the answers |
|---|---|---|
| GitHub Pages | Open the `web/` folder of this project on the Pages site | Nobody: it quotes the notes |
| Codespaces or your computer | Run the server (below) | It quotes the notes, or Claude writes them if you add a key |

GitHub Pages can't run Python, so there the page does the search itself and plays the answer through the same streaming code.

```bash
cd streaming-rag-chat
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. In Codespaces, click **Open in Browser** when it offers port 8000.

### Turn on Claude

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
RAG_MODE=claude uvicorn app.main:app --reload
```

Each question then costs a small amount. The server has no sign-in or rate limit, so don't put it on a public address with your key.

| Setting | Default | Use |
|---|---|---|
| `RAG_MODE` | `auto` | `auto` uses Claude when a key is set. `claude` or `demo` forces one |
| `CLAUDE_MODEL` | `claude-opus-5-6` | Any current Claude model. Opus 5.6 needs 30-day data retention |
| `CLAUDE_EFFORT` | `low` | Higher thinks longer before the first word |
| `DOCS_DIR` | `docs/` | Folder of `.md` and `.txt` files to answer from |

If you change `docs/`, run `python scripts/build_demo.py` to update the GitHub Pages version.

## How it works

```
question ──POST──▶ FastAPI ──▶ BM25 search ──▶ event: sources   (shown at once)
                              └▶ Claude stream ──▶ event: token  (many)
                                                 └▶ event: done  (or error)
```

| File | Job |
|---|---|
| `app/retriever.py` | Splits documents by heading and ranks passages with BM25 |
| `app/generators.py` | Streams from Claude, or quotes the passages in demo mode |
| `app/main.py` | The `/api/chat` endpoint |
| `web/sse.js` | Reads events from `fetch` |
| `web/app.js` | The page |
| `web/rag.js` | The search again, in JavaScript, for GitHub Pages |

Things to look at in the page:

- **Turn streaming off** and ask again. The total time is the same, but the wait feels longer.
- **Raw events** shows exactly what the server sent.
- **Stop** ends the server's request to Claude too, so you stop paying for the rest.
- **Ask something the notes don't cover.** It says so and doesn't guess.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

They need no key. A small stand-in server speaks Claude's streaming format, so the real SDK is used. The checks on the browser code need Node.js, and are skipped without it.

## Limits

- Search matches words, not meanings. "Car" won't find "vehicle". Vector search is the next step.
- A citation shows which passage a claim was linked to. It doesn't prove the passage supports it.
- Chats are kept in the page only, and disappear on reload.
