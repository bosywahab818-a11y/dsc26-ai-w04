"""Arabic-aware normalisation and Unicode tokenisation."""
from __future__ import annotations
import re

_DIACRITICS = {chr(c) for c in range(0x064B, 0x0653)} | {"\u0670"}
_ALEF = str.maketrans({"أ":"ا","إ":"ا","آ":"ا","ٱ":"ا","ى":"ي","ة":"ه"})
_DIGITS = str.maketrans({chr(0x0660+i):str(i) for i in range(10)} | {chr(0x06F0+i):str(i) for i in range(10)})

def normalize_ar(text: str) -> str:
    text = "".join(ch for ch in text if ch not in _DIACRITICS and ch != "\u0640")
    return " ".join(text.translate(_ALEF).translate(_DIGITS).lower().split())

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_ar(text), flags=re.UNICODE)
