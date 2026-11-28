"""Unit tests for PDF session-state caching and course attachment."""

from __future__ import annotations

import unittest

from classbuild.rag.document_state import (
    DOC_KEY,
    INDEX_KEY,
    SEARCH_KEY,
    attach_material_to_course,
    material_for_course,
    sync_learning_material,
)
from classbuild.rag.pdf_processor import process_pdf
from tests.pdf_fixtures import make_pdf


class DocumentStateTests(unittest.TestCase):
    def test_same_file_processed_once_and_change_clears_derived_state(self) -> None:
        pdf_a = make_pdf(["Python variables and dynamic typing."])
        pdf_b = make_pdf(["Python functions and loops."])
        calls: list[str] = []

        def counting_processor(name: str, data: bytes):
            calls.append(name)
            return process_pdf(name, data)

        state: dict = {}
        first = sync_learning_material(state, ("a.pdf", pdf_a), processor=counting_processor)
        self.assertTrue(first.processed_now)
        self.assertIsNotNone(first.document)

        state[INDEX_KEY] = "cached_index"
        state[SEARCH_KEY] = "cached_search"

        # Rerun with identical upload -> no reprocessing
        second = sync_learning_material(state, ("a.pdf", pdf_a), processor=counting_processor)
        self.assertFalse(second.processed_now)
        self.assertEqual(len(calls), 1)
        self.assertEqual(state[INDEX_KEY], "cached_index")

        # Replace with a different PDF -> clears old index/search and processes once
        third = sync_learning_material(state, ("b.pdf", pdf_b), processor=counting_processor)
        self.assertTrue(third.processed_now)
        self.assertEqual(len(calls), 2)
        self.assertNotIn(INDEX_KEY, state)
        self.assertNotIn(SEARCH_KEY, state)

        # Removing upload clears document
        cleared = sync_learning_material(state, None, processor=counting_processor)
        self.assertIsNone(cleared.document)
        self.assertNotIn(DOC_KEY, state)

    def test_unexpected_error_returns_generic_message(self) -> None:
        def exploding(name: str, data: bytes):
            raise RuntimeError("sensitive internal stack detail")

        state: dict = {}
        res = sync_learning_material(state, ("x.pdf", b"%PDF-1.4"), processor=exploding)
        self.assertIsNone(res.document)
        self.assertIsNotNone(res.error)
        self.assertNotIn("sensitive internal", res.error or "")

    def test_course_material_link_tracks_fingerprint(self) -> None:
        pdf_a = make_pdf(["Python lists and tuples."])
        pdf_b = make_pdf(["Different PDF content."])
        state: dict = {}
        sync_learning_material(state, ("a.pdf", pdf_a))
        attach_material_to_course(state)
        self.assertIsNotNone(material_for_course(state))

        sync_learning_material(state, ("a.pdf", pdf_b))
        self.assertIsNone(material_for_course(state))


if __name__ == "__main__":
    unittest.main()
