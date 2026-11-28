"""Unit tests for in-memory PDF upload validation, extraction, and cleaning."""

from __future__ import annotations

import unittest

from classbuild.rag.pdf_processor import (
    MAX_FILE_SIZE_BYTES,
    CorruptedPDFError,
    EmptyFileError,
    EncryptedPDFError,
    FileTooLargeError,
    InvalidFileError,
    NoExtractableTextError,
    clean_text,
    fingerprint,
    process_pdf,
)
from tests.pdf_fixtures import make_encrypted_pdf, make_pdf


class PDFProcessorTests(unittest.TestCase):
    def test_invalid_and_oversized_uploads_rejected(self) -> None:
        with self.assertRaises(InvalidFileError):
            process_pdf("notes.txt", b"%PDF-1.4 hello")
        with self.assertRaises(EmptyFileError):
            process_pdf("empty.pdf", b"")
        with self.assertRaises(FileTooLargeError):
            process_pdf("big.pdf", b"%PDF-1.4" + b"0" * MAX_FILE_SIZE_BYTES)
        with self.assertRaises(InvalidFileError):
            process_pdf("fake.pdf", b"not a pdf header")

    def test_valid_multipage_pdf_processed(self) -> None:
        raw = make_pdf(
            [
                "Python is dynamically typed. Lists are mutable and tuples are immutable.",
                None,
                "Functions in Python are defined with def and return values.",
            ]
        )
        doc = process_pdf("intro_python.pdf", raw)
        self.assertEqual(doc.filename, "intro_python.pdf")
        self.assertEqual(doc.fingerprint, fingerprint(raw))
        self.assertEqual(doc.page_count, 3)
        self.assertEqual(doc.extracted_pages, 2)
        self.assertEqual(doc.empty_pages, [2])
        self.assertGreaterEqual(doc.chunk_count, 2)
        self.assertIn("dynamically typed", doc.chunks[0].text)

    def test_scanned_corrupted_and_encrypted_pdfs(self) -> None:
        scanned = make_pdf([None, None])
        with self.assertRaises(NoExtractableTextError):
            process_pdf("scan.pdf", scanned)

        with self.assertRaises(CorruptedPDFError):
            process_pdf("broken.pdf", b"%PDF-1.4 broken binary content")

        enc = make_encrypted_pdf(["Secret Python text"], user_password="secret")
        with self.assertRaises(EncryptedPDFError):
            process_pdf("locked.pdf", enc)

    def test_clean_text_preserves_indentation_and_paragraphs(self) -> None:
        raw = "def greet():\r\n    print(  'hello'  )\r\n\r\n\r\nNext   line\x00!"
        cleaned = clean_text(raw)
        self.assertIn("    print( 'hello' )", cleaned)
        self.assertIn("\n\nNext line!", cleaned)
        self.assertNotIn("\x00", cleaned)


if __name__ == "__main__":
    unittest.main()
