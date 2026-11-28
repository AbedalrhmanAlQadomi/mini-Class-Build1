"""Session-state management for uploaded PDF learning materials."""

from __future__ import annotations

import logging
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

from classbuild.rag.models import ProcessedDocument
from classbuild.rag.pdf_processor import (
    PDFProcessingError,
    fingerprint,
    process_pdf,
)

logger = logging.getLogger(__name__)

DOC_KEY = "uploaded_document"
DOC_STATUS_KEY = "uploaded_document_status"
COURSE_MATERIAL_KEY = "course_material_fingerprint"
INDEX_KEY = "document_index"
SEARCH_KEY = "pdf_search_results"

_GENERIC_ERROR = "Could not process the uploaded PDF due to an unexpected error."


@dataclass(frozen=True)
class MaterialStatus:
    """Outcome of syncing the uploaded PDF into session state."""

    document: ProcessedDocument | None
    error: str | None
    processed_now: bool


def clear_learning_material(state: MutableMapping[str, Any]) -> None:
    """Remove the loaded PDF document and all derived state (status, index, search)."""
    for key in (DOC_KEY, DOC_STATUS_KEY, INDEX_KEY, SEARCH_KEY):
        state.pop(key, None)


def sync_learning_material(
    state: MutableMapping[str, Any],
    upload: tuple[str, bytes] | None,
    processor: Callable[[str, bytes], ProcessedDocument] | None = None,
) -> MaterialStatus:
    """Keep session state aligned with the current upload without reprocessing unchanged files."""
    if upload is None:
        clear_learning_material(state)
        return MaterialStatus(document=None, error=None, processed_now=False)

    filename, data = upload
    identity = (filename, fingerprint(data))
    cached_status = state.get(DOC_STATUS_KEY)
    if isinstance(cached_status, dict) and cached_status.get("identity") == identity:
        return MaterialStatus(
            document=state.get(DOC_KEY),
            error=cached_status.get("error"),
            processed_now=False,
        )

    # New or changed file: clear old document and derived state first.
    clear_learning_material(state)
    run_processor = processor or process_pdf
    try:
        document = run_processor(filename, data)
    except PDFProcessingError as exc:
        err_msg = str(exc)
        state[DOC_STATUS_KEY] = {"identity": identity, "error": err_msg}
        return MaterialStatus(document=None, error=err_msg, processed_now=True)
    except Exception:
        logger.exception("Unexpected error while processing PDF '%s'", filename)
        state[DOC_STATUS_KEY] = {"identity": identity, "error": _GENERIC_ERROR}
        return MaterialStatus(document=None, error=_GENERIC_ERROR, processed_now=True)

    state[DOC_KEY] = document
    state[DOC_STATUS_KEY] = {"identity": identity, "error": None}
    return MaterialStatus(document=document, error=None, processed_now=True)


def attach_material_to_course(state: MutableMapping[str, Any]) -> str | None:
    """Record the fingerprint of the currently loaded PDF on the active course."""
    doc = state.get(DOC_KEY)
    if isinstance(doc, ProcessedDocument):
        state[COURSE_MATERIAL_KEY] = doc.fingerprint
        return doc.fingerprint
    state.pop(COURSE_MATERIAL_KEY, None)
    return None


def material_for_course(state: MutableMapping[str, Any]) -> ProcessedDocument | None:
    """Return the loaded PDF only if its fingerprint matches the course's attached PDF."""
    expected_fp = state.get(COURSE_MATERIAL_KEY)
    doc = state.get(DOC_KEY)
    if not expected_fp or not isinstance(doc, ProcessedDocument):
        return None
    if doc.fingerprint != expected_fp:
        return None
    return doc
