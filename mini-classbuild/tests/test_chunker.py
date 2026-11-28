"""Unit tests for page-aware overlapping text chunking."""

from __future__ import annotations

import unittest

from classbuild.rag.chunker import chunk_pages, chunk_text
from classbuild.rag.models import PageText


class ChunkerTests(unittest.TestCase):
    def test_empty_and_short_text(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n  "), [])
        self.assertEqual(chunk_text("Short text.", chunk_size=100, chunk_overlap=20), ["Short text."])

    def test_size_limit_overlap_and_boundary_preference(self) -> None:
        para1 = "Python is dynamically typed. " * 12
        para2 = "Lists are mutable and tuples are immutable. " * 12
        text = f"{para1.strip()}\n\n{para2.strip()}"
        chunks = chunk_text(text, chunk_size=300, chunk_overlap=60)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(len(ch), 300)
        # Consecutive chunks should overlap by shared words
        words_0 = set(chunks[0].split()[-10:])
        words_1 = set(chunks[1].split()[:15])
        self.assertTrue(words_0 & words_1)

    def test_zero_overlap_and_very_long_word(self) -> None:
        long_word = "a" * 250
        chunks = chunk_text(long_word, chunk_size=100, chunk_overlap=0)
        self.assertEqual(len(chunks), 3)
        self.assertEqual("".join(chunks), long_word)

    def test_invalid_settings_rejected(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=100, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            chunk_text("hello", chunk_size=100, chunk_overlap=100)

    def test_chunks_never_span_pages(self) -> None:
        pages = [
            PageText(page_number=1, text="Page one about Python variables and dynamic typing."),
            PageText(page_number=2, text=""),
            PageText(page_number=3, text="Page three about functions and loops in Python."),
        ]
        chunks = chunk_pages(pages, source_filename="python.pdf", chunk_size=200, chunk_overlap=30)
        self.assertEqual([c.chunk_id for c in chunks], ["p1-c1", "p3-c1"])
        self.assertEqual([c.page_number for c in chunks], [1, 3])
        self.assertNotIn("Page three", chunks[0].text)
        self.assertNotIn("Page one", chunks[1].text)


if __name__ == "__main__":
    unittest.main()
