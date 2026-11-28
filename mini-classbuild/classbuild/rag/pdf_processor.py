"""In-memory PDF upload validation, text extraction, cleaning, and chunking."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import unicodedata

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from classbuild.rag.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
)
from classbuild.rag.models import PageText, ProcessedDocument

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


class PDFProcessingError(Exception):
    """Base error for PDF upload and extraction failures."""


class InvalidFileError(PDFProcessingError):
    """Raised when the uploaded file is not a valid PDF."""


class FileTooLargeError(PDFProcessingError):
    """Raised when the uploaded PDF exceeds MAX_FILE_SIZE_MB."""


class EmptyFileError(PDFProcessingError):
    """Raised when the uploaded file has zero bytes."""


class CorruptedPDFError(PDFProcessingError):
    """Raised when pypdf cannot parse the PDF structure."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a password-protected PDF cannot be decrypted."""


class NoExtractableTextError(PDFProcessingError):
    """Raised when no page in the PDF contains extractable text (e.g., scanned PDF)."""


def fingerprint(data: bytes) -> str:
    """Return the SHA-256 hex digest of raw PDF bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_upload(filename: str, data: bytes) -> None:
    """Validate filename extension, size, non-emptiness, and %PDF- header."""
    if not isinstance(filename, str) or not filename.strip().lower().endswith(".pdf"):
        raise InvalidFileError("Unsupported file type. Please upload a .pdf file.")
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise EmptyFileError("The uploaded PDF file is empty.")
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise FileTooLargeError(
            f"The PDF exceeds the {MAX_FILE_SIZE_MB} MB size limit."
        )
    header_window = bytes(data[:1024])
    if b"%PDF-" not in header_window:
        raise InvalidFileError(
            "The uploaded file does not appear to be a valid PDF (missing %PDF- header)."
        )


def clean_text(text: str) -> str:
    """Normalize PDF-extracted text while preserving paragraphs and leading indentation."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # Remove control characters except newline and tab.
    normalized = "".join(
        ch for ch in normalized if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        if not raw_line.strip():
            cleaned_lines.append("")
            continue
        # Preserve leading indentation; collapse repeated inline spaces/tabs.
        leading_match = re.match(r"^[ \t]*", raw_line)
        leading = leading_match.group(0) if leading_match else ""
        body = raw_line[len(leading) :].rstrip()
        body = re.sub(r"[ \t]{2,}", " ", body)
        cleaned_lines.append(f"{leading}{body}")

    joined = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines to a single blank line.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip("\n")


def extract_pages(data: bytes) -> list[PageText]:
    """Extract and clean text from every page of a PDF in memory."""
    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as exc:
        raise CorruptedPDFError(
            "Could not read the PDF file. It may be corrupted or incomplete."
        ) from exc
    except Exception as exc:
        raise CorruptedPDFError(
            "Could not open the PDF file. It may be damaged."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
        except Exception as exc:
            raise EncryptedPDFError(
                "This PDF is password-protected and cannot be read."
            ) from exc
        if not decrypt_result:
            raise EncryptedPDFError(
                "This PDF is password-protected and cannot be read."
            )

    try:
        raw_pages = list(reader.pages)
    except FileNotDecryptedError as exc:
        raise EncryptedPDFError(
            "This PDF is password-protected and cannot be read."
        ) from exc
    except Exception as exc:
        raise CorruptedPDFError("Could not read pages from the PDF file.") from exc

    if not raw_pages:
        raise CorruptedPDFError("The PDF contains no pages.")

    pages: list[PageText] = []
    for idx, page in enumerate(raw_pages, start=1):
        try:
            extracted = page.extract_text() or ""
        except FileNotDecryptedError as exc:
            raise EncryptedPDFError(
                "This PDF is password-protected and cannot be read."
            ) from exc
        except Exception as exc:
            logger.warning("Failed to extract text from page %d: %s", idx, exc)
            extracted = ""
        pages.append(PageText(page_number=idx, text=clean_text(extracted)))
    return pages


def process_pdf(
    filename: str,
    data: bytes,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> ProcessedDocument:
    """Validate, extract, clean, and chunk a PDF completely in memory."""
    validate_pdf_upload(filename, data)
    pages = extract_pages(data)

    empty_pages = [p.page_number for p in pages if not p.text.strip()]
    extracted_pages = len(pages) - len(empty_pages)
    if extracted_pages == 0:
        raise NoExtractableTextError(
            "No extractable text was found in this PDF. Scanned or image-only PDFs are not supported."
        )

    chunks = chunk_pages(
        pages,
        source_filename=filename.strip(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise NoExtractableTextError(
            "No extractable text chunks could be created from this PDF."
        )

    all_text = "\n\n".join(p.text for p in pages if p.text.strip())
    word_count = len(all_text.split())
    char_count = len(all_text)

    return ProcessedDocument(
        filename=filename.strip(),
        fingerprint=fingerprint(data),
        page_count=len(pages),
        extracted_pages=extracted_pages,
        empty_pages=empty_pages,
        word_count=word_count,
        char_count=char_count,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunks=chunks,
    )
