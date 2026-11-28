"""Semantic retrieval over PDF chunks using cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from classbuild.rag.embeddings import EmbeddingService
from classbuild.rag.models import ProcessedDocument

DEFAULT_TOP_K = 3


class RetrievalError(Exception):
    """Base error for semantic search and index mismatches."""


class EmptyQueryError(RetrievalError):
    """Raised when a search query is empty or whitespace-only."""


class NoDocumentError(RetrievalError):
    """Raised when semantic search is requested without a loaded PDF document."""


class IndexMismatchError(RetrievalError):
    """Raised when an embedding index does not match the given document."""


@dataclass(frozen=True)
class DocumentIndex:
    """Immutable embedding matrix bound to a specific ProcessedDocument."""

    document_fingerprint: str
    model_name: str
    chunk_ids: tuple[str, ...]
    embeddings: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.embeddings, dtype=np.float32).copy()
        arr.setflags(write=False)
        object.__setattr__(self, "embeddings", arr)

    @property
    def size(self) -> int:
        return len(self.chunk_ids)


@dataclass(frozen=True)
class SearchResult:
    """One ranked chunk returned by semantic search."""

    rank: int
    chunk_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute vectorized cosine similarity of one query vector against every row of matrix."""
    q = np.asarray(query, dtype=np.float32)
    m = np.asarray(matrix, dtype=np.float32)

    if q.ndim != 1:
        raise ValueError(f"Query vector must be 1D, got shape {q.shape}.")
    if m.ndim != 2:
        raise ValueError(f"Matrix must be 2D, got shape {m.shape}.")
    if m.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has {q.shape[0]}, matrix has {m.shape[1]}."
        )
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(m)):
        raise ValueError("Vectors must contain only finite values.")

    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        raise ValueError("Query vector cannot have zero length.")

    m_norms = np.linalg.norm(m, axis=1)
    if np.any(m_norms == 0.0):
        raise ValueError("Matrix contains a zero-length vector.")

    dots = m @ q
    scores = dots / (m_norms * q_norm)
    return np.clip(scores, -1.0, 1.0).astype(np.float32)


def build_index(
    document: ProcessedDocument, service: EmbeddingService
) -> DocumentIndex:
    """Embed all chunks of a ProcessedDocument in one batched call."""
    if document is None:
        raise NoDocumentError("No PDF document is loaded.")
    texts = [chunk.text for chunk in document.chunks]
    embeddings = service.embed_texts(texts)
    chunk_ids = tuple(chunk.chunk_id for chunk in document.chunks)
    return DocumentIndex(
        document_fingerprint=document.fingerprint,
        model_name=service.model_name,
        chunk_ids=chunk_ids,
        embeddings=embeddings,
    )


def check_index(index: DocumentIndex, document: ProcessedDocument) -> None:
    """Verify that index belongs to document and matches its chunk IDs."""
    if document is None:
        raise NoDocumentError("No PDF document is loaded.")
    if index is None:
        raise IndexMismatchError("Document index is missing.")
    if index.document_fingerprint != document.fingerprint:
        raise IndexMismatchError(
            "Embedding index does not match the currently loaded PDF document."
        )
    expected_ids = tuple(chunk.chunk_id for chunk in document.chunks)
    if index.chunk_ids != expected_ids:
        raise IndexMismatchError(
            "Embedding index chunk IDs do not match the document chunks."
        )
    if index.embeddings.shape[0] != len(expected_ids):
        raise IndexMismatchError(
            "Embedding index row count does not match the document chunks."
        )


def search(
    index: DocumentIndex,
    document: ProcessedDocument,
    query: str,
    service: EmbeddingService,
    top_k: int = DEFAULT_TOP_K,
) -> list[SearchResult]:
    """Embed query and return the top_k most similar chunks in stable descending order."""
    if document is None:
        raise NoDocumentError("No PDF document is loaded.")
    if not isinstance(query, str) or not query.strip():
        raise EmptyQueryError("Please enter a search question.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    check_index(index, document)
    query_vec = service.embed_query(query.strip())
    scores = cosine_similarity(query_vec, index.embeddings)

    # Stable sort descending by score; ties preserve original document order.
    order = np.argsort(-scores, kind="mergesort")
    limit = min(top_k, len(document.chunks))
    results: list[SearchResult] = []
    for rank, idx in enumerate(order[:limit], start=1):
        chunk = document.chunks[int(idx)]
        results.append(
            SearchResult(
                rank=rank,
                chunk_id=chunk.chunk_id,
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(scores[int(idx)]),
            )
        )
    return results
