import random
import string
import pytest
from bayyina.chunking import chunk_text

def test_random_chunk_invariants():
    rng = random.Random(20261127)
    alphabet = string.ascii_letters + "     \n\t.!?؟۔"
    for case in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 1800)))
        max_chars = rng.randint(1, 120)
        overlap = rng.randint(0, max_chars - 1)
        chunks = chunk_text(f"d{case}", text, max_chars, overlap)
        assert [c.chunk_id for c in chunks] == [f"d{case}#{i}" for i in range(len(chunks))]
        assert all(text[c.start:c.end] == c.text for c in chunks)
        assert all(c.text and not c.text[0].isspace() and not c.text[-1].isspace() for c in chunks)
        assert all(len(c.text) <= max_chars for c in chunks)
        assert all(chunks[i].start < chunks[i+1].start for i in range(len(chunks)-1))
        for i, c in enumerate(chunks):
            for pos in range(c.start, c.end):
                if not text[pos].isspace():
                    assert any(other.start <= pos < other.end for other in chunks)
            if i:
                prev = chunks[i-1]
                assert prev.end - c.start <= overlap
                assert not text[prev.end:c.start].strip()
                starts_midword = c.start > 0 and not text[c.start-1].isspace()
                ended_midword = prev.end < len(text) and not text[prev.end-1].isspace() and not text[prev.end].isspace()
                assert not starts_midword or ended_midword

def test_chunk_arguments_and_blank_text():
    assert chunk_text("x", "") == []
    assert chunk_text("x", " \n\t") == []
    for args in [(0,0), (10,-1), (10,10)]:
        with pytest.raises(ValueError):
            chunk_text("x", "abc", args[0], args[1])
    chunks = chunk_text("long", "x" * 2000, 500, 50)
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == 2000
