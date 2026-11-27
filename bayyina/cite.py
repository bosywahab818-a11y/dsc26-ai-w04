"""Citation verification and compact source-span formatting."""
from __future__ import annotations
from bayyina.types import Hit

def _collapse(value: str) -> str:
    return " ".join(value.split())

def verify_citation(quote: str, document: str, start: int, end: int) -> bool:
    if not (0 <= start < end <= len(document)):
        return False
    q = _collapse(quote)
    return bool(q) and q in _collapse(document[start:end])

def format_citation(hit: Hit, max_quote: int = 160) -> str:
    quote = _collapse(hit.text)
    if len(quote) > max_quote:
        prefix = quote[:max_quote]
        boundary = prefix.rfind(" ")
        if boundary >= 0:
            prefix = prefix[:boundary]
        quote = prefix + "…"
    return f'[{hit.doc_id}:{hit.start}-{hit.end}] "{quote}"'
