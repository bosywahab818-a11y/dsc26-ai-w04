"""Reciprocal-rank fusion and dense + lexical retrieval."""
from __future__ import annotations
import numpy as np
from bayyina.bm25 import BM25Index
from bayyina.types import Chunk, Embedder, Hit, Reranker

def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, cid in enumerate(ranking, 1):
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, *, k1: float = 1.5,
                 b: float = 0.75, reranker: Reranker | None = None):
        self.chunks = list(chunks)
        self.embedder, self.reranker = embedder, reranker
        self._by_id = {c.chunk_id: c for c in self.chunks}
        self.bm25 = BM25Index(k1, b)
        self.bm25.add(self.chunks)
        self._matrix = np.asarray(embedder.embed([c.text for c in self.chunks]))

    def search(self, query: str, top_k: int = 5, candidates: int = 50) -> list[Hit]:
        if not query or not query.strip() or top_k <= 0 or candidates <= 0 or not self.chunks:
            return []
        lexical = self.bm25.search(query, candidates)
        qvec = np.asarray(self.embedder.embed([query]))[0]
        dense_scores = self._matrix @ qvec
        dense_order = sorted(range(len(self.chunks)),
                             key=lambda i: (-float(dense_scores[i]), self.chunks[i].chunk_id))[:candidates]
        dense = [self.chunks[i].chunk_id for i in dense_order]
        fused = rrf([[cid for cid, _ in lexical], dense])[:candidates]
        hits = [Hit(c.chunk_id, c.doc_id, c.start, c.end, c.text, score)
                for cid, score in fused for c in [self._by_id[cid]]]
        if self.reranker is not None and hits:
            scores = self.reranker(query, hits)
            hits = [Hit(h.chunk_id, h.doc_id, h.start, h.end, h.text, float(s))
                    for h, s in zip(hits, scores)]
            hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]
