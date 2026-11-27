# AI usage

## Tools used, and for what

ChatGPT was used to interpret the W4 specification and help draft the Arabic normaliser, offset-
preserving chunker, hand-written BM25, reciprocal-rank fusion, hybrid retrieval, citation utilities,
randomized chunk regression tests, and documentation. The official DSC types, offline embedder,
synthetic contracts, public queries, dependency file, lockfile, and public tests were retained. No
external search or ranking library was added.

## Where AI-written chunking or BM25 code can break a specification rule

A chunker can violate coverage if it trims trailing whitespace and then uses the trimmed end as the
next starting offset, or it can exceed the overlap limit when a hard mid-word cut is handled
incorrectly. The implementation keeps the original cut offset for progression and only overlaps a
hard mid-word cut. I added randomized checks for exact source slices, chunk length, ordered IDs,
coverage, overlap, and mid-word start rules.

## Recall@3 and why hybrid did or did not win

| Retriever | recall@3 | queries missed |
|---|---:|---|
| BM25 only | 10/12 = **0.833** | q03, q12 |
| Dense only (HashingEmbedder) | 10/12 = **0.833** | q03, q12 |
| Hybrid (RRF) | 10/12 = **0.833** | q03, q12 |

Hybrid did not win on the public set because the spelling-based hashing embedder produced no
additional relevant top-three results beyond BM25; a semantic multilingual embedder may add
complementary matches.
