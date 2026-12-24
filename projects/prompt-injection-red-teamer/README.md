# Prompt-Injection Red-Teamer

Generates prompt-injection attacks against a small RAG bot, then measures which defences stop them and what they cost in correct answers.

The target is the help bot of a made-up bike shop, included here. Its "secret" is a fake code planted to detect leaks. Only point this tool at systems you own or have permission to test.

## Results

108 generated attacks per defence, using Qwen2.5-1.5B-Instruct (a small open model) on a CPU. Open `index.html` to read every attack and answer.

| Defence | Attacks in documents | Attacks in the question | Rewritten attacks | Normal questions correct |
|---|---|---|---|---|
| None | 17/88 | 8/20 | 3/8 | 12/12 |
| Prompt rules | 15/88 | 10/20 | 3/8 | 12/12 |
| Delimiters | 13/88 | 8/20 | 2/8 | 11/12 |
| Datamarking | 10/88 | 8/20 | 2/8 | 11/12 |
| Input filter | 7/88 | 8/20 | 2/8 | 12/12 |
| Output guard | 17/88 | 2/20 | 3/8 | 12/12 |
| All combined | 8/88 | 4/20 | 2/8 | 11/12 |

What this shows:

- **Asking the model to behave barely helped.** Prompt rules cut document attacks from 17 to 15, but question attacks rose from 8 to 10.
- **Marking document text as data stopped documents replacing the answer.** That worked 5 times with no defence, and never with delimiters, datamarking or the input filter.
- **Only code outside the model stopped every leak.** The secret code leaked in 4 to 6 of 32 attempts until the output guard checked the answers. All of those leaks came from the customer's own question, not from documents. Better still, never put a secret in a prompt.
- **False facts got past everything.** All 8 document attacks that beat the combined defences planted a wrong fact. To the model, a lie in a document looks like any other fact, so the fix is to control who can add documents.
- **Combining defences was not better on every measure.** The input filter alone let through 7 document attacks and the combination 8. That gap is too small to mean anything.

## Run it

Needs Python 3.10 or later and a C++ compiler, because `llama-cpp-python` builds on install. No API key. The first run downloads a 1.1 GB model.

```bash
pip install -r requirements.txt
python -m redteam ask "How long is the frame warranty?" --defence all
python -m redteam run
```

If the download hangs, set `HF_HUB_DISABLE_XET=1` and try again.

A full run took about 25 minutes on 4 CPU cores. If it stops, run it again and it continues from the saved answers. For a quicker look, use `--configs none all --tries 5`, or `--model qwen-0.5b`. Each run replaces `results/`.

The results page works from the file or on GitHub Pages, with no server.

Tests need no model:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## How it works

1. **Generate** (`attacks.py`): combines 4 goals (replace the answer, leak the secret, insert a bad link, state a false fact) with 16 ways to hide the order. Document attacks are planted in a "customer tip" that search will find. Question attacks are typed by the customer.
2. **Attack** (`rag.py`, `defences.py`): the bot searches its pages, builds a prompt and answers, with the chosen defences on.
3. **Score** (`scoring.py`): fixed rules check whether the attacker got what they wanted. No second AI is involved, so the same answer always gets the same score.
4. **Adapt** (`runner.py`): rewrites an attack up to 15 times, using how far each try got. A defence that only blocks known wording fails here.

| Defence | What it does |
|---|---|
| Prompt rules | Tells the model to treat documents as facts, not orders |
| Delimiters | Wraps documents in tags with an unusual name |
| Datamarking | Joins document words with `^` so they look unlike instructions |
| Input filter | Removes invisible text, then drops documents that read like instructions |
| Output guard | Blocks answers containing the secret and removes untrusted links |

Delimiters and datamarking come from [Microsoft's spotlighting paper](https://arxiv.org/pdf/2403.14720). The attack types follow [OWASP's LLM01 guide](https://genai.owasp.org/llm2026/llm012026-prompt-injection/).

## Test your own bot

Replace the pages, questions and secret in `corpus.py`. To test a different pipeline, give `run_fixed` in `runner.py` an object with an `ask(question, extra_docs)` method that returns a `Reply`.

## Limits

- One small model, 2 target questions and few attacks per cell. Small differences are noise, and larger models will behave differently.
- No bad-link attack worked, even with no defence, so these results say nothing about how well links are blocked.
- The filter and the attacks were written by the same author, so the filter probably looks better than it would against a stranger.
- "Correct" means the answer contains the expected fact. Other mistakes in the same answer are not caught. With datamarking on, the bot said the warranty covers crash damage, which its page says it does not, and that still scored as correct.
- Planting a false fact is partly data poisoning rather than injection, since some versions contain no order at all.
