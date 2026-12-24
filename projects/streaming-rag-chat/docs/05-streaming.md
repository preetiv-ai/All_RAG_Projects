# Streaming answers

## Why stream tokens
A language model writes an answer one token at a time. Streaming sends each piece to the reader as soon as it exists. The total time is about the same, but the reader starts reading much sooner, so the wait feels shorter. The reader can also stop a wrong answer early.

## Time to first token
Time to first token (TTFT) is the delay between sending a question and seeing the first piece of the answer. It includes the network, retrieval, and the model reading the prompt. In a RAG app, slow retrieval adds directly to time to first token. Tokens per second describes the speed after that point.

## Showing sources first
Retrieval finishes before generation starts, so a RAG interface can show the sources while the model is still starting. The reader gets something useful during the wait, and can judge the evidence before the answer.

## Buffering problems
If tokens arrive in one burst at the end, something between the server and the browser is buffering. Reverse proxies and compression are common causes. The X-Accel-Buffering: no header tells Nginx to pass the stream through.
