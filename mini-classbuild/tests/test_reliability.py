"""Offline reliability tests using httpx.MockTransport and the real Groq SDK."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from classbuild.config import get_settings
from classbuild.course_config import validate_course_config
from classbuild.llm import (
    AuthenticationError,
    GroqAPIError,
    GroqClient,
    GroqServerError,
    GroqTimeoutError,
    ModelNotFoundError,
    redact_secrets,
)
from classbuild.models.course import validate_outline
from classbuild.rag.embeddings import EmbeddingService
from classbuild.rag.pdf_processor import process_pdf
from classbuild.rag.retriever import build_index
from classbuild.services.course_generator import CourseGenerator
from classbuild.services.grounded_lesson_generator import GroundedLessonGenerator
from classbuild.services.lesson_generator import LessonValidationError
from classbuild.services.structured_output import StructuredGenerationError
from tests.embedding_fakes import FakeEncoder
from tests.fixtures import valid_lesson, valid_outline
from tests.pdf_fixtures import make_pdf
from tests.test_course_generator import FakeClient
from tests.test_lesson_generator import make_outline


def _chat_completion_json(content: str, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


def _client_with_transport(handler, *, max_retries: int | None = None, api_key: str = "gsk_secret_test_key_987654"):
    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    return GroqClient(
        api_key=api_key,
        model="openai/gpt-oss-20b",
        timeout_seconds=10,
        max_retries=max_retries,
        http_client=http_client,
    )


class RetryBudgetTests(unittest.TestCase):
    def test_temporary_500_retried_once_by_default(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(
                500,
                json={"error": {"message": "Temporary server error"}},
                request=request,
            )

        with patch.dict(os.environ, {"GROQ_MAX_RETRIES": ""}, clear=False):
            client = _client_with_transport(handler)
            with self.assertRaises(GroqServerError):
                client.generate("Hello")
        # Default max_retries=1 -> 1 initial attempt + 1 retry = 2 HTTP requests
        self.assertEqual(attempts, 2)

    def test_client_errors_4xx_never_retried(self) -> None:
        cases = [
            (400, GroqAPIError),
            (401, AuthenticationError),
            (403, AuthenticationError),
            (404, ModelNotFoundError),
        ]
        for status, expected_exc in cases:
            with self.subTest(status=status):
                attempts = 0

                def handler(request: httpx.Request, st: int = status) -> httpx.Response:
                    nonlocal attempts
                    attempts += 1
                    return httpx.Response(
                        st,
                        json={"error": {"message": f"HTTP {st} error"}},
                        request=request,
                    )

                client = _client_with_transport(handler, max_retries=2)
                with self.assertRaises(expected_exc):
                    client.generate("Hello")
                self.assertEqual(attempts, 1)

    def test_groq_max_retries_configurable_and_clamped(self) -> None:
        cases = [
            ("0", 0),
            ("1", 1),
            ("3", 3),
            ("99", 3),
            ("-4", 0),
            ("not_a_number", 1),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                with patch.dict(os.environ, {"GROQ_MAX_RETRIES": raw}, clear=False):
                    self.assertEqual(get_settings().max_retries, expected)

    def test_combined_sdk_and_json_retry_budget(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            # Attempt 1: 503 temporary failure (SDK retries -> Attempt 2)
            # Attempt 2: 200 with invalid JSON (structured_output retries -> Attempt 3)
            # Attempt 3: 200 with invalid JSON (budget exhausted -> StructuredGenerationError)
            if attempts == 1:
                return httpx.Response(
                    503,
                    json={"error": {"message": "Service unavailable"}},
                    request=request,
                )
            return httpx.Response(
                200,
                json=_chat_completion_json("not valid json"),
                request=request,
            )

        client = _client_with_transport(handler, max_retries=1)
        cfg = validate_course_config("Python", "Beginner", 3)
        with self.assertRaises(StructuredGenerationError):
            CourseGenerator(client).generate_outline(cfg)
        self.assertEqual(attempts, 3)


class SecretRedactionTests(unittest.TestCase):
    def test_api_key_redacted_from_errors(self) -> None:
        leaked_key = "gsk_superSecretKey1234567890"
        self.assertNotIn(leaked_key, redact_secrets(f"Invalid key {leaked_key} used"))
        self.assertIn("[redacted]", redact_secrets(f"Invalid key {leaked_key} used"))

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"error": {"message": f"Rejected API key {leaked_key}"}},
                request=request,
            )

        client = _client_with_transport(handler, max_retries=0, api_key=leaked_key)
        with self.assertRaises(AuthenticationError) as ctx:
            client.generate("Hello")
        self.assertNotIn(leaked_key, str(ctx.exception))
        self.assertIn("[redacted]", str(ctx.exception))

    def test_timeout_gives_readable_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        client = _client_with_transport(handler, max_retries=0)
        with self.assertRaises(GroqTimeoutError) as ctx:
            client.generate("Hello")
        self.assertIn("timed out", str(ctx.exception).lower())


class AuditRuleTests(unittest.TestCase):
    def test_duplicate_lesson_titles_rejected(self) -> None:
        data = valid_outline(3)
        data["lessons"][2]["title"] = "  LESSON   1   title "
        with self.assertRaises(ValidationError) as ctx:
            validate_outline(data)
        self.assertIn("Lesson titles must be different", str(ctx.exception))

    def test_uncited_page_mention_in_grounded_lesson_rejected(self) -> None:
        raw = make_pdf(["Python variables are dynamically typed and easy to use."])
        doc = process_pdf("python.pdf", raw)
        svc = EmbeddingService(model=FakeEncoder())
        idx = build_index(doc, svc)
        outline = make_outline(3)

        draft = valid_lesson(1, "Variables and Data Types", sections=2)
        draft["evidence_relevant"] = True
        draft["sections"][0]["source_ids"] = ["p1-c1"]
        draft["sections"][0]["explanation"] = (
            "Variables bind names to values (see page 4 for more details)."
        )
        draft["sections"][1]["source_ids"] = []

        gen = GroundedLessonGenerator(client=FakeClient(draft), embedding_service=svc)
        with self.assertRaises(LessonValidationError) as ctx:
            gen.generate_lesson(outline, 1, doc, idx)
        self.assertIn("page 4", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
