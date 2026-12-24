# RAG notes

## Chunk size
Small chunks are precise but lose context. Around 300 to 500 tokens worked best on my notes. Splitting at headings beat splitting at a fixed length.

## Hybrid search
Keyword search finds exact names and error codes. Embeddings find the same idea in different words. Merging the two rankings by position avoids having to compare their raw scores.

## When answers go wrong
Check retrieval first. In most of my failures the right passage was never in the prompt, so changing the prompt could not have helped.
