"""Character-offset-preserving text chunker."""

SEPARATORS = ("\n\n", "\n", ". ", "; ", ", ", " ")


def chunk_text(text, size=800, overlap=120, min_fill=0.6):
    """Split text into overlapping chunks. Each chunk keeps its exact
    (start, end) character positions in the original text."""
    if overlap >= size * min_fill:
        raise ValueError("overlap must be smaller than size * min_fill")
    chunks = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            # prefer a natural boundary in the last part of the window
            lo = start + int(size * min_fill)
            for sep in SEPARATORS:
                pos = text.rfind(sep, lo, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        if text[start:end].strip():
            chunks.append({"start": start, "end": end, "text": text[start:end]})
        if end >= n:
            break
        start = end - overlap
        # do not begin a chunk in the middle of a word
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks
