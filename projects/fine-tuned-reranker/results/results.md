| System | ndcg@10 | mrr@10 | hit@1 | hit@5 |
|---|---|---|---|---|
| BM25 only | 0.238 | 0.299 | 0.225 | 0.397 |
| Off-the-shelf reranker | 0.344 | 0.417 | 0.321 | 0.546 |
| Fine-tuned v1 (all accepted answers) | 0.334 | 0.410 | 0.329 | 0.518 |
| Fine-tuned v2 (retrieved answers only) | 0.369 | 0.446 | 0.356 | 0.565 |
| Best possible with these candidates | 0.588 | 0.750 | 0.750 | 0.750 |
