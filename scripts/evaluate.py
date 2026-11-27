"""Compute the W4 public-query recall@3 table from the supplied synthetic corpus."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from bayyina.bm25 import BM25Index
from bayyina.chunking import chunk_text
from bayyina.embedder import HashingEmbedder
from bayyina.hybrid import HybridRetriever

documents = {p.stem: p.read_text(encoding="utf-8") for p in sorted((ROOT / "data/contracts").glob("*.txt"))}
chunks = [chunk for doc_id, document in documents.items()
          for chunk in chunk_text(doc_id, document, max_chars=500, overlap=50)]
queries = [json.loads(line) for line in (ROOT / "data/queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
bm25 = BM25Index()
bm25.add(chunks)
embedder = HashingEmbedder()
matrix = embedder.embed([chunk.text for chunk in chunks])
hybrid = HybridRetriever(chunks, embedder)
by_id = {chunk.chunk_id: chunk for chunk in chunks}

def relevant(hit, ranges):
    return any(hit.doc_id == item["doc_id"] and hit.start < item["end"] and hit.end > item["start"]
               for item in ranges)

found = {"BM25 only": [], "Dense only": [], "Hybrid (RRF)": []}
for query in queries:
    ranges = query["relevant"]
    lexical = [by_id[cid] for cid, _ in bm25.search(query["query"], top_k=3)]
    qvec = embedder.embed([query["query"]])[0]
    order = sorted(range(len(chunks)), key=lambda i: (-float(matrix[i] @ qvec), chunks[i].chunk_id))[:3]
    dense = [chunks[i] for i in order]
    fused = hybrid.search(query["query"], top_k=3)
    found["BM25 only"].append(any(relevant(hit, ranges) for hit in lexical))
    found["Dense only"].append(any(relevant(hit, ranges) for hit in dense))
    found["Hybrid (RRF)"].append(any(relevant(hit, ranges) for hit in fused))

for name, results in found.items():
    missed = [queries[i]["qid"] for i, ok in enumerate(results) if not ok]
    print(f"{name}: {sum(results)}/{len(results)} = {sum(results)/len(results):.3f}; missed: {', '.join(missed) if missed else 'none'}")
