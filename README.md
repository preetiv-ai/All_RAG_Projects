# All RAG projects

One web page for 15 RAG projects. RAG (retrieval-augmented generation) means a system looks things up in documents before it answers. Pick a tool, try an example, then use your own text. Behind the page, each tool is its own program.

## Start it

You need [Python 3.11 or later](https://www.python.org/downloads/) and [Node.js 22.7 or later](https://nodejs.org/). Then run:

```
python start.py
```

The first start installs what it needs, which takes a few minutes. The page then opens at http://127.0.0.1:8000. The first time you use some tools, they download a search model from Hugging Face, usually 20 to 90 MB.

To run it on GitHub instead, open the repository in a Codespace. The settings are in `.devcontainer/`. GitHub Pages cannot run it, because Pages only hosts files.

## Who writes the answers

Every tool works without a language model, by quoting its sources or replaying a saved run. 12 of them can also write answers, chosen under "Answers written by":

- **A model on your computer, free.** Install [Ollama](https://ollama.com/) and run `ollama pull qwen2.5:3b`. Another OpenAI-style server works too: set `LOCAL_LLM_URL` and `LOCAL_LLM_MODEL`.
- **Claude, paid per use.** Set `ANTHROPIC_API_KEY` before you start the app. The key stays on the server and never reaches the page.

## The tools

| Tool | What it does | Project folder |
| --- | --- | --- |
| NZ visa rules bot | Ask about New Zealand visa rules and get the official law that answers. | `nz-immigration-faq-bot` |
| Table-aware RAG | Ask about numbers in PDF tables and see the exact cell the answer came from. | `table-aware-rag` |
| Personal second brain | Ask your own notes or a PDF a question and get the sentence that answers it. | `personal-second-brain` |
| Code RAG | Ask how Flask's source code does something and get the function that does it. | `code-rag` |
| English and te reo Māori RAG | Ask in English or te reo Māori and search documents in both. | `multilingual-rag` |
| Streaming RAG chat | Chat with a set of notes about RAG and watch the answer arrive word by word. | `streaming-rag-chat` |
| Long-term memory chatbot | Tell it something, close the app, come back another day and ask. | `long-term-memory-chatbot` |
| GraphRAG | Ask about Kubernetes and see passages that plain search cannot reach. | `multi-hop-graph-rag` |
| Multi-hop RAG | Answer a question that needs two or more facts, one search per step. | `multi-hop-graph-rag` |
| Query-rewriting RAG | Turn a follow-up such as "what about for kids?" into a question a search can use. | `query-rewriting-rag` |
| Long context vs RAG | Compare reading a whole Act with reading only the five best passages. | `long-context-vs-rag` |
| Fine-tuned reranker | See how a model trained on finance questions reorders search results. | `fine-tuned-reranker` |
| Hallucination detector | Paste an answer and its sources to see which sentences the sources do not support. | `rag-hallucination-detector` |
| Prompt-injection tester | Plant a hidden order in a made-up bike shop bot and see which defences stop it. | `prompt-injection-red-teamer` |
| RAG evaluation dashboard | Compare five ways to search on the same 380 questions and see which one finds the answer. | `rag-evaluation-dashboard` |

Each tool's page says how well it did when it was tested.

The RAG evaluation dashboard also has a fuller version of its own, made with Streamlit. [Its README](projects/rag-evaluation-dashboard/README.md) says how to open it or put it online.

## How it fits together

```
web/                 the page: one form builder and one set of result blocks for every tool
hub/app.py           the server: lists the tools, passes each request on, streams the reply back
backends/<tool>/     manifest.json describes the form and examples, adapter.py or adapter.mjs runs the project
projects/<project>/  a copy of each project's own code
```

A tool starts the first time it is used, in its own process, so one that crashes does not stop the others. Each tool answers one request at a time.

To add a tool, put its code in `projects/` and add a folder in `backends/` with a manifest and an adapter. The page needs no change.

The projects are also kept separately, one folder each. After changing one there, copy it in:

```
python scripts/sync_projects.py ../folder-with-the-projects
```

## Settings

| Variable | What it does |
| --- | --- |
| `ANTHROPIC_API_KEY` | Turns on Claude |
| `LOCAL_LLM_URL` | Address of the local model server, `http://localhost:11434` if not set |
| `LOCAL_LLM_MODEL` | Which local model to use, the first one found if not set |
| `HUB_DATA` | Where downloads and the memory chatbot's memories go, `data/` if not set |
| `HUB_TIMEOUT` | Seconds a tool may go quiet before it is stopped, 900 if not set |
| `HUB_ALLOWED_HOSTS` | Host names the server answers to, separated by commas |

There is no sign-in. The app only listens on your own computer, so do not put it on a public address with an API key set: anyone who found it could spend your credit.

## Tests

```
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

On Windows, use `.venv\Scripts\python`. The tests run every example of every tool.
