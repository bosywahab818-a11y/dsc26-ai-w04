"""A small BM25 implementation; no external search libraries."""
from __future__ import annotations
from collections import Counter
from math import log
from bayyina.normalize import tokenize
from bayyina.types import Chunk

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = float(k1), float(b)
        self._chunks = {}
        self._terms = {}
        self._lengths = {}
        self._df = Counter()
        self._avgdl = 0.0

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks, self._terms, self._lengths, self._df = {}, {}, {}, Counter()
        total = 0
        for c in chunks:
            tokens = tokenize(c.text)
            counts = Counter(tokens)
            self._chunks[c.chunk_id] = c
            self._terms[c.chunk_id] = counts
            self._lengths[c.chunk_id] = len(tokens)
            self._df.update(counts.keys())
            total += len(tokens)
        self._avgdl = total / len(chunks) if chunks else 0.0

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        terms, n = set(tokenize(query)), len(self._chunks)
        if not terms or not n or top_k <= 0:
            return []
        result = []
        for cid, counts in self._terms.items():
            dl, score = self._lengths[cid], 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    df = self._df[term]
                    idf = log(1 + (n - df + 0.5) / (df + 0.5))
                    score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            if score > 0:
                result.append((cid, score))
        result.sort(key=lambda x: (-x[1], x[0]))
        return result[:top_k]
