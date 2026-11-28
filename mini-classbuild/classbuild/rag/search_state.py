"""Session-state helpers for caching the embedding index and last search results."""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

from classbuild.rag.document_state import DOC_KEY, INDEX_KEY, SEARCH_KEY
from classbuild.rag.embeddings import EmbeddingService
from classbuild.rag.models import ProcessedDocument
from classbuild.rag.retriever import (
    DEFAULT_TOP_K,
    DocumentIndex,
    EmptyQueryError,
    NoDocumentError,
    SearchResult,
    build_index,
    search,
)


@dataclass(frozen=True)
class SearchOutcome:
    """Result of executing a semantic search in session state."""

    query: str
    results: list[SearchResult]
    index_built_now: bool


def has_current_index(
    state: MutableMapping[str, Any],
    document: ProcessedDocument,
    service: EmbeddingService,
) -> bool:
    """Return True if session state holds a valid index for document and service."""
    index = state.get(INDEX_KEY)
    if not isinstance(index, DocumentIndex):
        return False
    expected_ids = tuple(chunk.chunk_id for chunk in document.chunks)
    return (
        index.document_fingerprint == document.fingerprint
        and index.model_name == service.model_name
        and index.chunk_ids == expected_ids
    )


def get_or_build_index(
    state: MutableMapping[str, Any],
    document: ProcessedDocument,
    service: EmbeddingService,
) -> tuple[DocumentIndex, bool]:
    """Return cached DocumentIndex or build and cache a fresh one."""
    if has_current_index(state, document, service):
        return state[INDEX_KEY], False
    index = build_index(document, service)
    state[INDEX_KEY] = index
    return index, True


def run_search(
    state: MutableMapping[str, Any],
    query: str,
    service: EmbeddingService | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> SearchOutcome:
    """Validate document and query, reuse or build the index, and store search results."""
    state.pop(SEARCH_KEY, None)

    document = state.get(DOC_KEY)
    if not isinstance(document, ProcessedDocument):
        raise NoDocumentError("Upload a PDF before searching.")
    if not isinstance(query, str) or not query.strip():
        raise EmptyQueryError("Please enter a search question.")

    cleaned_query = query.strip()
    embed_service = service or EmbeddingService()
    index, built_now = get_or_build_index(state, document, embed_service)
    results = search(index, document, cleaned_query, embed_service, top_k=top_k)

    outcome = SearchOutcome(
        query=cleaned_query,
        results=results,
        index_built_now=built_now,
    )
    state[SEARCH_KEY] = {
        "fingerprint": document.fingerprint,
        "outcome": outcome,
    }
    return outcome


def current_results(state: MutableMapping[str, Any]) -> SearchOutcome | None:
    """Return stored search results only if they belong to the currently loaded PDF."""
    document = state.get(DOC_KEY)
    stored = state.get(SEARCH_KEY)
    if not isinstance(document, ProcessedDocument) or not isinstance(stored, dict):
        return None
    if stored.get("fingerprint") != document.fingerprint:
        return None
    outcome = stored.get("outcome")
    return outcome if isinstance(outcome, SearchOutcome) else None
