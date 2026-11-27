import pytest
from contractlens.ingestion.chunking import chunk_text

SAMPLE = ("Clause one states the payment terms. " * 40 + "\n\n"
          + "Clause two covers termination rights. " * 60)


def test_chunks_cover_text_with_exact_offsets():
    chunks = chunk_text(SAMPLE, size=800, overlap=120)
    assert chunks[0]["start"] == 0
    assert chunks[-1]["end"] == len(SAMPLE)
    for c in chunks:
        assert c["text"] == SAMPLE[c["start"]:c["end"]]
        assert 0 < c["end"] - c["start"] <= 800
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur["start"] <= prev["end"]   # no gaps
        assert cur["start"] > prev["start"]  # always moves forward


def test_text_without_spaces_still_makes_progress():
    text = "a" * 5000
    chunks = chunk_text(text, size=800, overlap=120)
    assert chunks[-1]["end"] == 5000
    assert all(c["end"] - c["start"] <= 800 for c in chunks)


def test_empty_and_short_text():
    assert chunk_text("") == []
    short = chunk_text("Short contract.")
    assert len(short) == 1 and (short[0]["start"], short[0]["end"]) == (0, 15)


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("x" * 10, size=100, overlap=70)