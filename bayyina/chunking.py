"""Offset-preserving chunker following the W4 structural cut rules."""
from __future__ import annotations
from bayyina.types import Chunk

_SENTENCE_ENDS = ".!?؟۔\n"

def chunk_text(doc_id: str, text: str, max_chars: int = 500, overlap: int = 50) -> list[Chunk]:
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("require max_chars > 0 and 0 <= overlap < max_chars")
    n = len(text)
    if not text or text.isspace():
        return []
    chunks: list[Chunk] = []
    start = 0
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break
        if n - start <= max_chars:
            end = n
        else:
            window = text[start:start + max_chars]
            lo = max_chars // 2
            paragraph = [i for i in range(lo, max_chars + 1) if i >= 2 and window[i-2:i] == "\n\n"]
            if paragraph:
                cut = max(paragraph)
            else:
                sentence = [i+1 for i in range(max(lo - 1, 0), max_chars) if window[i] in _SENTENCE_ENDS]
                if sentence:
                    cut = max(sentence)
                else:
                    spaces = [i+1 for i in range(max(lo - 1, 0), max_chars) if window[i].isspace()]
                    cut = max(spaces) if spaces else max_chars
            end = start + cut
        chunk_end = end
        while chunk_end > start and text[chunk_end-1].isspace():
            chunk_end -= 1
        if chunk_end > start:
            i = len(chunks)
            chunks.append(Chunk(doc_id, f"{doc_id}#{i}", start, chunk_end, text[start:chunk_end]))
        if end >= n:
            break
        midword = end > 0 and end < n and not text[end-1].isspace() and not text[end].isspace()
        if midword:
            next_start = max(start+1, end-overlap)
            while next_start < end and text[next_start].isspace():
                next_start += 1
        else:
            next_start = end
            while next_start < n and text[next_start].isspace():
                next_start += 1
        if next_start <= start:
            next_start = start+1
        start = next_start
    return chunks
