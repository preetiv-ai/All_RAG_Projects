# Chunking

## Why documents are split
Chunking splits a document into smaller passages before they are indexed. A search result should be small enough to be about one thing, and large enough to make sense when it is read alone.

## Choosing a chunk size
Small chunks match a question precisely but can lose the context around a sentence. Large chunks keep context but mix several topics, which weakens the match and uses more of the prompt. A few hundred words is a common starting point, and the right size should be measured on your own questions.

## Splitting on structure
Split on headings and paragraphs before you split on length. A chunk that follows the author's own sections rarely cuts an idea in half. Store the document title and section heading with each chunk so that a short passage still says what it is about.

## Overlap
Overlap repeats the last sentence or two of one chunk at the start of the next. It protects an answer that crosses a boundary. The cost is a larger index and some duplicate results.
