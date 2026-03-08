"""
Chunker — splits text into overlapping fixed-size chunks.

Week 1: Simple fixed-size chunking (easy to understand, good baseline).
Week 2 upgrade ideas:
  - Semantic chunking (split on embedding similarity drops)
  - Recursive character splitting (respect sentence/paragraph boundaries)
  - Section-aware chunking (detect paper sections like Abstract, Methods...)
"""

CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 100   # overlap between consecutive chunks


def chunk_text(
    text: str,
    chunk_size: int    = CHUNK_SIZE,
    overlap: int       = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks of ~chunk_size characters.
    Tries to break at sentence boundaries ('. ') for cleaner chunks.
    """
    text   = text.strip()
    chunks = []
    start  = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            # Try to find a sentence boundary near the end of the window
            boundary = text.rfind(". ", start, end)
            if boundary != -1 and boundary > start + chunk_size // 2:
                end = boundary + 1  # include the period

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap  # slide forward with overlap

    return chunks


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "This is sentence one. This is sentence two. " * 30
    result = chunk_text(sample)
    print(f"Input length : {len(sample)} chars")
    print(f"Chunks       : {len(result)}")
    print(f"Chunk 0      : {result[0][:80]}...")
    print(f"Chunk 1      : {result[1][:80]}...")
