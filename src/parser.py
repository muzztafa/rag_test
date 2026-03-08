"""
PDF Parser — extracts (page_number, text) tuples from a PDF.
Uses pymupdf (fitz) for best text quality; falls back to pypdf.
"""

from pathlib import Path


def parse_pdf(path: Path) -> list[tuple[int, str]]:
    """
    Returns a list of (page_num, text) tuples.
    Tries pymupdf first (better), then pypdf as fallback.
    """
    try:
        return _parse_with_pymupdf(path)
    except ImportError:
        return _parse_with_pypdf(path)


def _parse_with_pymupdf(path: Path) -> list[tuple[int, str]]:
    import fitz  # pymupdf

    doc    = fitz.open(str(path))
    pages  = []
    for page in doc:
        text = page.get_text("text").strip()
        if text:
            pages.append((page.number + 1, text))
    doc.close()
    return pages


def _parse_with_pypdf(path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages  = []
    for i, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages
