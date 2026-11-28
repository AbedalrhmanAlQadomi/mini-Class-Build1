"""Page-aware overlapping text chunker."""

from __future__ import annotations

from collections.abc import Sequence

from classbuild.rag.models import DocumentChunk, PageText

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer.")
    if (
        not isinstance(chunk_overlap, int)
        or isinstance(chunk_overlap, bool)
        or chunk_overlap < 0
    ):
        raise ValueError("chunk_overlap must be a non-negative integer.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _find_cut(text: str, start: int, limit: int) -> int:
    """Choose a clean cut point in the second half of [start, limit]."""
    if limit >= len(text):
        return len(text)

    window = text[start:limit]
    half = len(window) // 2

    # Prefer paragraph breaks, then sentence endings, then line/clause/word boundaries.
    for sep in ("\n\n", ". ", "! ", "? ", "\n", "; ", ", ", " "):
        idx = window.rfind(sep, half)
        if idx != -1:
            cut = start + idx + len(sep)
            if cut > start:
                return cut

    return limit


def _next_start(text: str, start: int, end: int, chunk_overlap: int) -> int:
    """Choose where the next chunk begins, snapping to a word boundary when possible."""
    if chunk_overlap == 0:
        return end

    target = max(start + 1, end - chunk_overlap)
    # Snap forward slightly to a word boundary if we landed inside a word.
    if target < end and not text[target - 1].isspace() and not text[target].isspace():
        ws = text.find(" ", target, end)
        nl = text.find("\n", target, end)
        candidates = [pos for pos in (ws, nl) if pos != -1]
        if candidates:
            snapped = min(candidates) + 1
            if snapped < end:
                target = snapped

    # Skip leading whitespace for clean chunks.
    while target < end and text[target].isspace():
        target += 1

    return target if target > start else end


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks of at most chunk_size characters."""
    _validate(chunk_size, chunk_overlap)
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        limit = min(start + chunk_size, length)
        end = _find_cut(cleaned, start, limit)
        piece = cleaned[start:end].strip()
        if piece and (not chunks or piece != chunks[-1]):
            chunks.append(piece)
        if end >= length:
            break
        next_pos = _next_start(cleaned, start, end, chunk_overlap)
        if next_pos <= start:
            next_pos = end
        start = next_pos

    return chunks


def chunk_pages(
    pages: Sequence[PageText],
    source_filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Chunk each PDF page independently so chunks never span pages."""
    _validate(chunk_size, chunk_overlap)
    all_chunks: list[DocumentChunk] = []
    global_index = 0

    for page in pages:
        pieces = chunk_text(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for local_idx, piece in enumerate(pieces, start=1):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"p{page.page_number}-c{local_idx}",
                    source_filename=source_filename,
                    page_number=page.page_number,
                    chunk_index=global_index,
                    text=piece,
                )
            )
            global_index += 1

    return all_chunks
