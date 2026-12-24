# Long-term memory chatbot

A chatbot that remembers what you tell it after the session ends. It runs in the browser: tell it something, press **Start new session**, jump ahead a week or six months, and ask.

## Try it

Host this folder on GitHub Pages, or run it locally:

    python3 -m http.server 8000

Then open http://localhost:8000. Opening `index.html` as a file does not work, because the page has to load its model. The first visit downloads about 40 MB. Memories are saved in your browser only.

## How it works

1. **Extract.** Written rules pick facts about you out of each message. Questions and small talk are skipped.
2. **Store.** Each fact is turned into a 384-number vector by all-MiniLM-L6-v2 and saved with its date and session.
3. **Update.** Facts with one current value, such as home, employer or an appointment date, replace the older value. The old one is kept for questions like "Where did I live before?"
4. **Recall.** Each question is compared with every memory by meaning, plus matching words, names and dates. If nothing is close enough, the bot says it doesn't know.
5. **Reply.** Without a key, the bot quotes your own words. With an Anthropic API key, Claude writes the reply and decides what to save. The key stays in the open tab.

## Results

### Consistency across sessions

Three invented people talk to the bot over 15 sessions. The store is saved and reopened between sessions and the chat is discarded. Then come 50 questions, each worded three ways and asked on two later days (300 answers). These use the built-in replies, not Claude.

| Bot | Right answers | Questions right all 6 times |
|---|---|---|
| No memory | 24.0% | 12 of 50 |
| Memory that is never updated | 72.7% | 32 of 50 |
| **Long-term memory** | **84.0%** | **36 of 50** |

| Type of question | No memory | Never updated | Long-term memory |
|---|---|---|---|
| Details from one session | 0% | 100% | 86.1% |
| Facts from several sessions | 0% | 100% | 66.7% |
| Facts that changed | 0% | 37.5% | 81.3% |
| Dates and lengths of time | 0% | 100% | 100% |
| Things it was never told | 100% | 69.4% | 80.6% |

Updating has a cost. When a new fact replaces a sentence that held two facts, the second one gets harder to find, which is why the never-updated bot does better on the first two rows.

The rules were tuned on five other people (`conversations-dev.json`, 94.5%). An earlier test set scored 79.3% on its first run and was then moved into that tuning set. The score above is the first run on the current test set. A date bug it exposed was fixed afterwards, which did not change the score. The same author wrote the conversations and the rules, so expect less on real chats.

### Search on a public benchmark

[LongMemEval](https://arxiv.org/abs/2410.10813) hides the answer to a question among about 50 past chat sessions. This tests the search step only, on 190 evenly spaced questions from the [cleaned "S" set](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned). Questions about what the assistant said, and questions with no answer, are left out.

| What is stored, how it is searched | Every needed session in the top 5 |
|---|---|
| Whole messages, meaning only | 88.9% |
| Whole messages, meaning + words and names | 92.1% |
| Single sentences, meaning only | 93.7% |
| **Single sentences, meaning + words and names (used here)** | **94.7%** |

At least one needed session was in the top 5 for 97.9%. The differences between rows are a handful of questions each. This is not a full LongMemEval score, which also grades the written answer.

## Known limits

- English only.
- The built-in replies miss some synonyms: "Who fixes my car?" does not find "My mechanic is Lani".
- They can confuse near neighbours, such as answering about a physio when asked about an optometrist.
- The Claude mode was tested against a stand-in for the API, not the live service, and has no accuracy score yet.
- Memories are not encrypted. Anyone using the same browser profile can read them.

## Run the tests

Node 22 or later. The first two need nothing installed.

    node --test
    node eval/sessions.mjs test --misses

For LongMemEval, download `longmemeval_s_cleaned.json` (277 MB) from the link above:

    npm install --no-save onnxruntime-node
    node eval/longmemeval.mjs path/to/longmemeval_s_cleaned.json 0 1 40 > out.json
    node eval/summarise.mjs out.json

## Files

- `memory.js`: extract, store, update and recall
- `reply.js`: built-in replies. `claude.js`: replies and extraction by Claude
- `dates.js`: works out "last Friday" and "in three weeks"
- `embed.js`: text to vectors
- `eval/`: conversations, scripts and results. `test/`: unit tests
- `model/`, `vendor/`: third-party files, see below

## Third-party files

- [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2), 8-bit ONNX version, Apache 2.0
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT
- [Hugging Face tokenizers.js](https://github.com/huggingface/tokenizers.js), Apache 2.0
- [Anthropic TypeScript SDK](https://github.com/anthropics/anthropic-sdk-typescript), MIT
