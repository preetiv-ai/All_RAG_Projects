# Embeddings and vector search

## What an embedding is
An embedding is a list of numbers that represents the meaning of a text. A model produces it, and texts with similar meanings get vectors that point in similar directions. Cosine similarity measures how close two directions are.

## Vector search
Vector search embeds the question and returns the passages whose embeddings are nearest. It finds paraphrases that share no words with the question. It can miss exact identifiers, such as a part number, that carry little general meaning.

## Hybrid search
Hybrid search runs keyword search and vector search together, then merges the two lists. Reciprocal rank fusion is a simple way to merge them: each passage earns 1 / (k + rank) from each list, and the sums decide the final order. It uses ranks only, so the two kinds of score never need to be on the same scale.

## Reranking
A reranker reads the question and one passage together and scores how well they fit. It is slower than the first search, so it is run on a short list of candidates only.
