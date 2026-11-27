# Retrieval evaluation

**Setup:** all eight official synthetic contracts, `chunk_text(..., max_chars=500, overlap=50)`,
`HashingEmbedder()`, and the 12 official public queries. A query counts as found when at least one
of its top-three chunks overlaps a relevant range in the same document.

| Retriever | recall@3 | queries missed |
|---|---:|---|
| BM25 only | 10/12 = **0.833** | q03, q12 |
| Dense only (HashingEmbedder) | 10/12 = **0.833** | q03, q12 |
| Hybrid (RRF) | 10/12 = **0.833** | q03, q12 |

**Interpretation:** On this small public set, the character 3-gram hashing embedder retrieves the
same number of queries as BM25, and RRF does not improve the result. The misses (q03 and q12)
suggest that the current chunking / representation does not surface the exact English lease notice
and agency jurisdiction spans in the top three; a multilingual semantic embedding model and a
cross-encoder reranker are sensible next experiments.

Reproduce with `uv run python scripts/evaluate.py`.
