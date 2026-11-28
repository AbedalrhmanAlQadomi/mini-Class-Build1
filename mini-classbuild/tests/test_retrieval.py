"""Unit tests for EmbeddingService, cosine_similarity, retriever, and search_state."""

from __future__ import annotations

import unittest

import numpy as np

from classbuild.rag.document_state import sync_learning_material
from classbuild.rag.embeddings import (
    EmbeddingInputError,
    EmbeddingModelUnavailableError,
    EmbeddingService,
    InvalidEmbeddingError,
)
from classbuild.rag.pdf_processor import process_pdf
from classbuild.rag.retriever import (
    IndexMismatchError,
    build_index,
    cosine_similarity,
    search,
)
from classbuild.rag.search_state import current_results, run_search
from tests.embedding_fakes import BrokenEncoder, FakeEncoder
from tests.pdf_fixtures import make_pdf


class RetrievalTests(unittest.TestCase):
    def _sample_doc(self):
        raw = make_pdf(
            [
                "Python is dynamically typed and variables do not need explicit type declarations.",
                "In Python, lists are mutable sequences while tuples are immutable sequences.",
                "Python functions are defined using the def keyword and can return values.",
            ]
        )
        return process_pdf("python_guide.pdf", raw)

    def test_cosine_similarity_known_values(self) -> None:
        q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        m = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        scores = cosine_similarity(q, m)
        self.assertAlmostEqual(float(scores[0]), 1.0, places=5)
        self.assertAlmostEqual(float(scores[1]), 0.0, places=5)
        self.assertAlmostEqual(float(scores[2]), -1.0, places=5)

        with self.assertRaises(ValueError):
            cosine_similarity(np.zeros(3, dtype=np.float32), m)

    def test_embedding_service_validation_and_errors(self) -> None:
        svc_bad_shape = EmbeddingService(model=BrokenEncoder(output=np.ones((1, 10))))
        with self.assertRaises(InvalidEmbeddingError):
            svc_bad_shape.embed_texts(["hello"])

        svc_err = EmbeddingService(model=BrokenEncoder(error=RuntimeError("offline")))
        with self.assertRaises(EmbeddingModelUnavailableError):
            svc_err.embed_texts(["hello"])

        svc_ok = EmbeddingService(model=FakeEncoder())
        with self.assertRaises(EmbeddingInputError):
            svc_ok.embed_query("   ")

    def test_top_k_ordering_and_metadata(self) -> None:
        doc = self._sample_doc()
        encoder = FakeEncoder()
        service = EmbeddingService(model=encoder)
        index = build_index(doc, service)

        results = search(index, doc, "What is the difference between lists and tuples?", service, top_k=3)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].page_number, 2)
        self.assertIn("mutable", results[0].text)
        self.assertGreaterEqual(results[0].score, results[1].score)

        # Index from another document is rejected
        other_doc = process_pdf("other.pdf", make_pdf(["Kubernetes pods and containers."]))
        with self.assertRaises(IndexMismatchError):
            search(index, other_doc, "lists", service)

    def test_index_cached_and_invalidated_on_pdf_change(self) -> None:
        pdf_a = make_pdf(
            [
                "Python is dynamically typed.",
                "Lists are mutable and tuples are immutable.",
            ]
        )
        pdf_b = make_pdf(["Functions are defined with def in Python."])
        encoder = FakeEncoder()
        service = EmbeddingService(model=encoder)
        state: dict = {}

        sync_learning_material(state, ("a.pdf", pdf_a))
        out1 = run_search(state, "dynamically typed", service=service)
        self.assertTrue(out1.index_built_now)
        self.assertEqual(len(encoder.calls), 2)  # 1 batch for doc + 1 for query

        out2 = run_search(state, "lists and tuples", service=service)
        self.assertFalse(out2.index_built_now)
        self.assertEqual(len(encoder.calls), 3)  # only query embedded

        sync_learning_material(state, ("b.pdf", pdf_b))
        self.assertIsNone(current_results(state))
        out3 = run_search(state, "functions", service=service)
        self.assertTrue(out3.index_built_now)


if __name__ == "__main__":
    unittest.main()
