# AI usage

## Tools used, and for what

ChatGPT was used to interpret the W4 specification and help draft the Arabic normaliser, offset-
preserving chunker, hand-written BM25, reciprocal-rank fusion, hybrid retrieval, citation utilities,
randomized chunk regression tests, and documentation. The official DSC types, offline embedder,
synthetic contracts, public queries, dependency file, lockfile, and public tests were retained. No
external search or ranking library was added.

## Where AI-written chunking or BM25 code can break a specification rule

The first AI-written chunker draft excluded a valid sentence/space cut point exactly at the lower
bound of the second-half window: it started scanning marker positions at `max_chars // 2`, but
the specification defines the cut point as one character after the marker. I found this by comparing
the loop indices with the formal definition of `c`, then changed the scan to include marker index
`max(0, max_chars // 2 - 1)`. I also added randomized checks for exact source slices, chunk length,
ordered IDs, coverage, overlap, and mid-word start rules.

## Recall@3 and why hybrid did or did not win

| Retriever | recall@3 | queries missed |
|---|---:|---|
| BM25 only | 10/12 = **0.833** | q03, q12 |
| Dense only (HashingEmbedder) | 10/12 = **0.833** | q03, q12 |
| Hybrid (RRF) | 10/12 = **0.833** | q03, q12 |

Hybrid did not win on the public set because the spelling-based hashing embedder produced no
additional relevant top-three results beyond BM25; a semantic multilingual embedder may add
complementary matches.
