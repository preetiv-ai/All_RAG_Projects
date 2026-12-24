# What RAG is

## The idea
Retrieval-augmented generation (RAG) means looking up relevant text first, then asking a language model to answer using that text. The model reads the retrieved passages in its prompt. It does not need to have memorised them during training.

RAG has two stages. The retriever finds a few passages that match the question. The generator writes an answer from those passages.

## When to use RAG
Use RAG when answers depend on private documents, on facts that change often, or on sources the reader wants to check. If all your text fits comfortably in one prompt, try sending all of it first, because that removes the retrieval step and its mistakes.

RAG is not the same as fine-tuning. Fine-tuning changes how a model behaves by updating its weights. RAG changes what the model can read, so you can update a document without training anything.

## How RAG fails
Most RAG failures start in retrieval. If the right passage is missing from the prompt, the model either refuses, guesses, or answers a slightly different question. Check what was retrieved before you change the prompt.
